"""Source-only qualification of complete force-plate walking trials.

Rigid placement preserves the native marker geometry and clock. The pelvis
marker centroid is a proxy, not a physical root or full-body clearance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file


def read(path, reader_path):
    sys.path.insert(0, str(reader_path.resolve()))
    import c3d

    if c3d.__version__ != "0.6.0" or Path(c3d.__file__).resolve().parent.parent != reader_path.resolve():
        raise ValueError("unexpected C3D reader")
    with path.open("rb") as stream:
        r = c3d.Reader(stream)
        labels = [str(s).strip() for s in r.point_labels]
        units = [str(s).strip() for s in r.get("ANALOG:UNITS").string_array]
        channels = r.get("FORCE_PLATFORM:CHANNEL").int16_array
        corners = r.get("FORCE_PLATFORM:CORNERS").float_array.astype(float) / 1000
        if (r.point_rate != 250 or r.analog_rate != 1000
                or list(r.get("POINT:UNITS").string_array) != ["mm"]
                or not np.array_equal(r.get("FORCE_PLATFORM:TYPE").int16_array, [3, 3])
                or channels.shape != (2, 8) or sorted(channels.ravel()) != list(range(1, 17))
                or corners.shape != (2, 4, 3) or units != ["N"] * 16
                or len(set(labels)) != len(labels) or not np.isfinite(corners).all()):
            raise ValueError("unexpected native C3D schema")
        frames, points, analog = [], [], []
        for frame, p, a in r.read_frames():
            frames.append(frame)
            points.append(p.copy())
            analog.append(a.copy())
        if frames != list(range(r.first_frame, r.last_frame + 1)):
            raise ValueError("native clock is incomplete")
    p = np.asarray(points, dtype=float)
    a = np.asarray(analog, dtype=float)
    if (p.shape != (len(frames), len(labels), 5) or a.shape != (len(frames), 16, 4)
            or not np.isfinite(p).all() or not np.isfinite(a).all() or (p[:, :, 3] < 0).any()):
        raise ValueError("incomplete markers or analog samples")
    # C3D type-3: channels 5–8 within each declared plate are Fz1..4.
    force = -a[:, channels[:, 4:] - 1, :].sum(axis=2)
    return dict(labels=labels, xyz=p[:, :, :3] / 1000, force=force, corners=corners,
                first_frame=frames[0], last_frame=frames[-1], fps=250)


def markers(data, names):
    return data["xyz"][:, [data["labels"].index(k) for k in names]]


def contact(data):
    """Use measured vertical force and assigned foot marker proximity.

    The protocol assigns right foot to plate 1 and left foot to plate 2.
    No COP or exact sole contact is inferred from the marker hull.
    """
    force = data["force"]
    supported = force >= 20
    plausible = np.zeros(supported.shape[:2], dtype=bool)
    for k, side in enumerate(("R", "L")):
        corners = data["corners"][k]
        poly = Polygon(corners[:, :2])
        if not poly.is_valid or poly.area <= 0 or np.ptp(corners[:, 2]) > .015:
            raise ValueError("invalid plate surface")
        foot = markers(data, [side + s for s in (" HEEL", " FOOT LAT", " FOOT MED")])
        for t, f in enumerate(foot):
            hull = MultiPoint(f[:, :2]).convex_hull
            plausible[t, k] = (hull.distance(poly) <= .03
                               and -.03 <= min(f[:, 2]) - corners[:, 2].mean() <= .12)
    return supported, plausible


def place(data, scene):
    root = markers(data, ["R ILIAC", "SACRUM", "L ILIAC"]).mean(axis=1)
    # Native plate centers define walking axis and the fixed seam, without
    # choosing a favorable phase or fitting an observation/model outcome.
    centers = data["corners"].mean(axis=1)
    axis = centers[1, :2] - centers[0, :2]
    axis /= np.linalg.norm(axis)
    lateral = np.array([axis[1], -axis[0]])
    basis = np.stack([lateral, axis], axis=1)
    seam = centers.mean(axis=0)
    xy = (root[:, :2] - seam[:2]) @ basis
    events = crossings(xy, data["fps"])
    if len(events) != 1 or events[0]["direction"] != "entry":
        raise ValueError("not a single forward native passage through the seam")
    t = events[0]["time_s"]
    dx = (scene.doorway_min_x + scene.doorway_max_x) / 2 - events[0]["x_m"]
    offset = np.array([dx, scene.partition_y])
    world = xy + offset
    floor = walkable_floor(scene)
    path = LineString(world)
    supported, plausible = contact(data)
    clock = (np.arange(len(root))[:, None] * 4 + np.arange(4)[None, :]) / 1000
    window = abs(clock - t) <= .2
    assigned = supported & plausible[:, :, None]
    # Each 1000Hz sample is credited if at least one expected foot is near
    # its instrumented plate in the corresponding native 250Hz frame.
    loaded = supported.any(axis=1)
    measured = assigned.any(axis=1)
    coverage = float(measured[window].mean()) if window.any() else 0.
    contact_counts = supported.sum(axis=(0, 2))
    plausible_fraction = (assigned.sum(axis=(0, 2)) / np.maximum(contact_counts, 1)).tolist()
    checks = dict(
        single_entry=True,
        complete_approach_departure=bool(t >= .3 and (len(root)-1)/250-t >= .3
        and xy[0, 1] <= -.35 and xy[-1, 1] >= .35),
        center_clearance=bool(floor.covers(path) and path.distance(floor.boundary) >= .20),
        two_measured_contacts=bool((contact_counts >= 100).all()),
        assigned_contact=all(v >= .95 for v in plausible_fraction),
        crossing_contact=coverage >= .90,
    )
    row = dict(native_frames=len(root), first_frame=data["first_frame"], last_frame=data["last_frame"],
               native_seconds=(len(root)-1)/250, native_to_world_xy=basis.tolist(),
               native_origin_m=seam.tolist(), world_offset_xy=offset.tolist(),
               crossing_time_s=t, start_normal_m=float(xy[0,1]), end_normal_m=float(xy[-1,1]),
               clearance_m=float(path.distance(floor.boundary)), contained=bool(floor.covers(path)),
               loaded_samples=contact_counts.tolist(), plausible_loaded_fraction=plausible_fraction,
               crossing_window_samples=int(window.sum()), crossing_window_loaded_fraction=float(loaded[window].mean()),
               crossing_window_assigned_fraction=coverage, checks=checks, passed=all(checks.values()))
    return row, world, t


def paired_clearance(paths, times, gap=.9):
    """Exact minimum center separation on common piecewise-linear clock."""
    starts = [-times[0], gap-times[1]]
    ends = [s+(len(p)-1)/250 for s,p in zip(starts,paths,strict=True)]
    lo, hi = max(starts), min(ends)
    if lo >= hi:
        return dict(overlap_seconds=0., minimum_center_separation_m=None, passed=False)
    clocks = [s+np.arange(len(p))/250 for s,p in zip(starts,paths,strict=True)]
    ticks = sorted({lo, hi, *(float(t) for c in clocks for t in c if lo<t<hi)})
    d = np.column_stack([np.interp(ticks,clocks[0],paths[0][:,k])-np.interp(ticks,clocks[1],paths[1][:,k])
                         for k in range(2)])
    delta = np.diff(d,axis=0)
    u = np.clip(-(d[:-1]*delta).sum(axis=1)/np.maximum((delta*delta).sum(axis=1),1e-20),0,1)
    separation = float(np.linalg.norm(d[:-1]+u[:,None]*delta,axis=1).min())
    return dict(overlap_seconds=hi-lo, minimum_center_separation_m=separation,
                crossing_gap_seconds=gap, starts_seconds=starts, passed=separation>=.45)


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path,digest in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=digest:
            raise ValueError("bound input differs: "+path)
    folder=Path(f["source_folder"])
    acq=json.loads((folder/"acquisition.json").read_bytes())
    if set(acq["files"])!={"static.c3d","walk-1.c3d","walk-2.c3d"}:
        raise ValueError("source membership differs")
    for name,r in acq["files"].items():
        if sha256_file(folder/name)!=r["sha256"]:
            raise ValueError("source member differs")
    reader=Path(f["reader_path"])
    static=read(folder/"static.c3d",reader)
    walks=[read(folder/name,reader) for name in ("walk-1.c3d","walk-2.c3d")]
    if (len(static["labels"])!=62 or any(len(w["labels"])!=54 or not set(w["labels"])<=set(static["labels"]) for w in walks)
            or any(w["labels"]!=walks[0]["labels"] or not np.array_equal(w["corners"],static["corners"]) for w in walks)):
        raise ValueError("static/gait source mismatch")
    static_force=static["force"].sum(axis=1)
    if not (static_force.mean()>100 and (static_force>20).all()):
        raise ValueError("static reference does not establish force sign")
    scene,_=reference_classroom()
    arms=[place(w,scene) for w in walks]
    pair=paired_clearance([a[1] for a in arms],[a[2] for a in arms])
    passed=all(a[0]["passed"] for a in arms) and pair["passed"]
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],
                decision="native_close_source_candidate_only" if passed else "native_close_source_gate_failed",
                static=dict(frames=len(static["xyz"]),markers=len(static["labels"]),
                            mean_total_vertical_force_n=float(static_force.mean())),
                walks=[a[0] for a in arms],pair=pair)
    out=Path(f["result_path"]);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="bindings"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
