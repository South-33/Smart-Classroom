"""Screen native labeled U-turns with independently recorded insole pressure."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings, digest, placements
from pipeline.passage.training.classroom_scene import reference_classroom


SEGMENTS = ("Pelvis L5 L3 T12 T8 Neck Head RightShoulder RightUpperArm RightForeArm "
            "RightHand LeftShoulder LeftUpperArm LeftForeArm LeftHand RightUpperLeg "
            "RightLowerLeg RightFoot RightToe LeftUpperLeg LeftLowerLeg LeftFoot LeftToe").split()
POSE = [f"position_{s}_{axis}" for s in SEGMENTS for axis in "xyz"]
POSE += [f"orientation_{s}_{q}" for s in SEGMENTS for q in ("q1", "qi", "qj", "qk")]
PRESSURE = [f"{side}_{sensor}_norm" for side in ("Left", "Right") for sensor in
            ("Hallux", "Toes", "Met1", "Met3", "Met5", "Arch", "Heel_R", "Heel_L")]
LABELS = ["walk_orientation", "walk_mode", "insoles_LeftFoot_on_ground", "insoles_RightFoot_on_ground"]
TURNS = {"turn_around_clockwise", "turn_around_counterclockwise"}


def read_columns(path, names):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        columns = ["time", "task", *names]
        if any(header.count(c) != 1 for c in columns):
            raise ValueError(f"missing or duplicate columns in {path.name}")
        idx = [header.index(c) for c in columns]
        rows = [[row[i] for i in idx] for row in reader]
    if not rows:
        raise ValueError("empty source")
    a = np.asarray(rows)
    if not np.all(a[:, 1] == "C"):
        raise ValueError("unexpected course")
    t = a[:, 0].astype(float)
    if not np.isfinite(t).all() or not np.isin(np.diff(t), [16, 17]).all():
        raise ValueError("unexpected native timestamp grid")
    return t, a[:, 2:]


def turn_windows(t, labels):
    orientation, mode = labels[:, 0], labels[:, 1]
    starts = np.r_[0, np.flatnonzero(orientation[1:] != orientation[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, len(t) - 1]
    rows = []
    for a, b in zip(starts, ends):
        if orientation[a] not in TURNS:
            continue
        # Include the complete independently labeled turn plus one second on either side.
        lo = int(np.searchsorted(t, t[a] - 1000, side="right") - 1)
        hi = int(np.searchsorted(t, t[b] + 1000, side="left"))
        complete = lo >= 0 and hi < len(t)
        eligible = (complete and np.all(mode[lo:hi+1] == "walk")
                    and not any(v in TURNS for v in orientation[lo:a])
                    and not any(v in TURNS for v in orientation[b+1:hi+1]))
        rows.append(dict(label=str(orientation[a]), label_start=int(a), label_end=int(b),
                         start=lo, end=hi, eligible=bool(eligible)))
    return rows


def read_source(folder):
    t, pose = read_columns(folder / "xsens.csv", POSE)
    pt, pressure = read_columns(folder / "insoles.csv", PRESSURE)
    lt, labels = read_columns(folder / "labels.csv", LABELS)
    if not np.array_equal(t, pt) or not np.array_equal(t, lt):
        raise ValueError("processed modality timestamp mismatch")
    pose, pressure = pose.astype(float), pressure.astype(float)
    if not np.isfinite(pose).all() or not np.isfinite(pressure).all():
        raise ValueError("incomplete pose or pressure")
    if not ((pressure >= 0) & (pressure <= 1)).all():
        raise ValueError("normalized pressure out of range")
    if not np.isin(labels[:, 2:], ["True", "False"]).all():
        raise ValueError("unexpected insole contact labels")
    # Pressure is independently sensed; the supplied on-ground labels are derived from it.
    supported = (labels[:, 2:] == "True") & (pressure.reshape(-1, 2, 8).max(2) > 0)
    return t, pose[:, :3], supported, turn_windows(t, labels)


def inspect_source(folder):
    t, _, supported, windows = read_source(folder)
    return dict(frames=len(t), elapsed_ms=float(t[-1]-t[0]),
                dt_ms=np.unique(np.diff(t)).tolist(), complete_pose_fields=len(POSE),
                complete_pressure_fields=len(PRESSURE), shared_processed_clock=True,
                supported_ticks=supported.sum(0).tolist(), windows=windows)


def native_times(arms, t):
    for arm in arms:
        for event in arm["events"]:
            # placements(..., fps=1) returns fractional source indices.
            event["time_s"] = float(np.interp(event["time_s"], np.arange(len(t)), t) - t[0]) / 1000
        if len(arm["events"]) == 2:
            arm["return_gap_s"] = arm["events"][1]["time_s"] - arm["events"][0]["time_s"]
    return arms


def screen(root, t, supported, scene):
    rows = []
    for yaw in range(0, 360, 15):
        theta = np.deg2rad(yaw)
        xy = root[:, :2] @ np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        y = xy[:, 1] - xy[:, 1].min()
        if min(y[0], y[-1]) < .55 or len(crossings(np.column_stack((xy[:, 0], y-.25)), 1)) != 2:
            continue
        arms = native_times(placements(np.column_stack((xy[:, 0], root[:, 2], -xy[:, 1])), scene, 1), t)
        passed = (all(a["contained"] and a["clearance_m"] >= .20 for a in arms)
                  and [len(a["events"]) for a in arms] == [2, 2, 0]
                  and arms[0]["return_gap_s"] <= 1.3 and arms[0]["crossing_dx_m"] >= .25)
        row = dict(yaw_deg=yaw, pass_geometry=bool(passed), arms=arms)
        if passed:
            lo, hi = [e["time_s"] * 1000 + t[0] for e in arms[1]["events"]]
            support = supported[(t >= lo) & (t <= hi)]
            row["support_ticks"] = support.sum(0).tolist()
            row["support_samples"] = len(support)
            row["supported_samples"] = int(support.any(1).sum())
            row["pass_support"] = bool(len(support) and support.any(0).all() and support.any(1).mean() >= .9)
        rows.append(row)
    return rows


def run(freeze_path):
    spec = json.loads(freeze_path.read_bytes())
    for name, expected in spec["bindings"]["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("input hash mismatch: " + name)
    t, root, support, windows = read_source(Path(spec["source"]))
    scene, _ = reference_classroom()
    for w in windows:
        sl = slice(w["start"], w["end"]+1)
        w["rows"] = screen(root[sl], t[sl], support[sl], scene) if w["eligible"] else []
    selected = next((dict(window=i, **r) for i, w in enumerate(windows) for r in w["rows"]
                     if r.get("pass_support")), None)
    result = dict(kind="passage_newbee_native_turn_screen", freeze_sha256=digest(freeze_path),
                  windows=windows, selected=selected,
                  decision="source_candidate_only" if selected else "reject_pilot",
                  limits="Inertially reconstructed pelvis origin, not optical ground truth or body clearance. "
                         "Insole contact labels and normalized pressure, not calibrated force or sole geometry. "
                         "Processed timestamps match; manual synchronization uncertainty remains.")
    Path(spec["result_path"]).write_bytes((json.dumps(result, indent=2)+"\n").encode())
    print(json.dumps(dict(decision=result["decision"], selected=selected, windows=[
        dict(label=w["label"], start=w["start"], end=w["end"], eligible=w["eligible"],
             candidates=len(w["rows"]), passes=sum(r["pass_geometry"] for r in w["rows"])) for w in windows]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", nargs="?", type=Path)
    parser.add_argument("--inspect-source", type=Path)
    args = parser.parse_args()
    if bool(args.freeze) == bool(args.inspect_source):
        parser.error("provide either freeze or --inspect-source")
    if args.inspect_source:
        print(json.dumps(inspect_source(args.inspect_source), indent=2))
    else:
        run(args.freeze)
