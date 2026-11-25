"""Bounded HOLD native-clock geometry screen, before any mesh or model fit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import (
    crossings, digest, placements,
)
from pipeline.passage.training.classroom_scene import reference_classroom


def read_hips(path):
    header, motion = path.read_text().split("MOTION\n")
    words = header.split()
    prefix = "HIERARCHY ROOT Z_UP_WORLD_ORIGIN { OFFSET 0.00000 0.00000 0.00000 CHANNELS 3 Xrotation Zrotation Yrotation JOINT Hips { OFFSET 0.00 0.00 0.00 CHANNELS 6 Xposition Yposition Zposition Xrotation Zrotation Yrotation".split()
    if words[:len(prefix)] != prefix:
        raise ValueError("unexpected HOLD root channels")
    for side in ("Left", "Right"):
        for end in ("Heel", "Toe"):
            if words.count(side + "Sole" + end + "_Estimated") != 1:
                raise ValueError("missing or duplicate estimated sole anchor")
    lines = motion.splitlines()
    count = int(lines[0].removeprefix("Frames: "))
    dt = float(lines[1].removeprefix("Frame Time: "))
    channels = sum(int(words[i+1]) for i, word in enumerate(words) if word == "CHANNELS")
    a = np.loadtxt(lines[2:])
    if (dt != .008333 or a.shape != (count, channels)
            or not np.isfinite(a).all() or np.any(a[:, :3] != 0)):
        raise ValueError("unexpected motion clock, extent or world rotation")
    return a[:, 3:6], dt


def screen(root, scene):
    rows = []
    for yaw in range(0, 360, 15):
        theta = np.deg2rad(yaw)
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
        xy = root[:, :2] @ rot.T
        y = xy[:, 1]
        for i in range(180, len(y)-180):
            if (y[i] != y[i-180:i+181].min()
                    or y[i-180]-y[i] < .55 or y[i+180]-y[i] < .55):
                continue
            crop = xy[i-180:i+181].copy()
            pilot = crop.copy()
            pilot[:, 1] -= pilot[:, 1].min() + .25
            row = dict(yaw_deg=yaw, center_index=i, first_index=i-180,
                       last_index=i+180)
            n = len(crossings(pilot, 120))
            if n != 2:
                rows.append(dict(row, pass_geometry=False, pilot_crossings=n))
                continue
            gltf = np.column_stack([crop[:, 0], root[i-180:i+181, 2], -crop[:, 1]])
            arms = placements(gltf, scene, 120)
            passed = (all(a["contained"] and a["clearance_m"] >= .20 for a in arms)
                      and [len(a["events"]) for a in arms] == [2, 2, 0]
                      and arms[0]["return_gap_s"] <= 1.3
                      and arms[0]["crossing_dx_m"] >= .25)
            rows.append(dict(row, pass_geometry=bool(passed), arms=arms))
    return rows


def run(freeze_path):
    freeze = json.loads(freeze_path.read_text())
    for name, expected in freeze["bindings"]["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("input hash mismatch: " + name)
    scene, _ = reference_classroom()
    takes = []
    for name in freeze["takes"]:
        root, dt = read_hips(Path(name))
        rows = screen(root, scene)
        takes.append(dict(path=name, frames=len(root), frame_time_s=dt,
                          rows=rows, passes=sum(r["pass_geometry"] for r in rows)))
    pilot = takes[0]
    if len(pilot["rows"]) != 6 or pilot["passes"] != 0:
        raise ValueError("exploratory pilot did not reproduce")
    selected = next((dict(path=t["path"], **r) for t in takes
                     for r in sorted(t["rows"], key=lambda r: (r["center_index"], r["yaw_deg"]))
                     if r["pass_geometry"]), None)
    result = dict(freeze_sha256=digest(freeze_path), takes=takes, selected=selected,
                  candidates=sum(len(t["rows"]) for t in takes),
                  passes=sum(t["passes"] for t in takes),
                  decision="geometry_pass_only" if selected else "reject_screened_takes",
                  limitations="Center geometry only; no measured support, body collision, visual or observation qualification; finite crop/yaw grid.")
    Path(freeze["result_path"]).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "takes"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    run(parser.parse_args().freeze)
