"""Audit native HOLD sole anchors before retargeting a mesh."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run


def read_bvh(path):
    header, motion = path.read_text().split("MOTION\n")
    words = iter(header.split())
    if next(words) != "HIERARCHY":
        raise ValueError("missing BVH hierarchy")
    joints = {}
    channels = 0

    def expect(token):
        if next(words) != token:
            raise ValueError("expected " + token)

    def joint(name, parent):
        nonlocal channels
        expect("{")
        expect("OFFSET")
        offset = np.array([float(next(words)) for _ in range(3)])
        expect("CHANNELS")
        count = int(next(words))
        labels = [next(words) for _ in range(count)]
        if name in joints:
            raise ValueError("duplicate joint")
        joints[name] = (parent, offset, labels, slice(channels, channels+count))
        channels += count
        while (token := next(words)) != "}":
            if token == "JOINT":
                joint(next(words), name)
            elif token == "End":
                expect("Site")
                expect("{")
                expect("OFFSET")
                for _ in range(3):
                    float(next(words))
                expect("}")
            else:
                raise ValueError("unexpected hierarchy token " + token)

    expect("ROOT")
    joint(next(words), None)
    if next(words, None) is not None:
        raise ValueError("trailing hierarchy")
    lines = motion.splitlines()
    count = int(lines[0].removeprefix("Frames: "))
    dt = float(lines[1].removeprefix("Frame Time: "))
    rows = np.loadtxt(lines[2:])
    if dt != .008333 or rows.shape != (count, channels) or not np.isfinite(rows).all():
        raise ValueError("unexpected native clock or motion extent")
    return joints, rows


def rotation(axis, angles):
    """Column-vector active rotation about a local channel axis."""
    index = "XYZ".index(axis)
    a, b = (index+1)%3, (index+2)%3
    c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
    out = np.zeros((len(angles), 3, 3))
    out[:, index, index] = 1
    out[:, a, a] = out[:, b, b] = c
    out[:, a, b], out[:, b, a] = -s, s
    return out


def evaluate(joints, rows):
    """Compose BVH channel transforms in authored order, without retargeting."""
    poses = {}
    for name, (parent, offset, labels, columns) in joints.items():
        pos = np.broadcast_to(offset, (len(rows), 3)).copy()
        rot = np.broadcast_to(np.eye(3), (len(rows), 3, 3)).copy()
        for label, v in zip(labels, rows[:, columns].T, strict=True):
            axis = "XYZ".index(label[0])
            if label[1:] == "position":
                pos += rot[:, :, axis]*v[:, None]
            elif label[1:] == "rotation":
                rot = rot @ rotation(label[0], v)
            else:
                raise ValueError("unknown channel " + label)
        if parent is not None:
            p, r = poses[parent]
            pos = p + (r @ pos[:, :, None])[:, :, 0]
            rot = r @ rot
        poses[name] = (pos, rot)
    return poses


def measure(root, points):
    z = points[:, :, 2]
    speed = np.linalg.norm(np.diff(points[:, :, :2], axis=0), axis=2)*120
    root_speed = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1)*120
    near = z <= .02
    airborne = ~near.any(axis=1)
    shared = near[:-1] & near[1:]
    sliding = shared.any(axis=1) & np.all(~shared | (speed >= .2), axis=1)
    slow = root_speed <= 1.0
    low_motion = np.linalg.norm(np.diff(points, axis=0), axis=2)*120 <= .15
    return dict(
        frames=len(root), min_z_m=float(z.min()), max_lowest_z_m=float(z.min(1).max()),
        airborne_ticks=int(airborne.sum()), longest_airborne_ticks=longest_run(airborne),
        longest_slow_airborne_intervals=longest_run(airborne[:-1] & airborne[1:] & slow),
        longest_penetration_ticks=longest_run(z.min(1)<-.01),
        longest_all_shared_sliding_intervals=longest_run(sliding),
        longest_slow_shared_sliding_intervals=longest_run(sliding & slow),
        no_shared_intervals=int((~shared.any(axis=1)).sum()),
        longest_low_motion_near_floor_intervals=[longest_run(x) for x in (shared & low_motion).T],
        root_speed_min_m_s=float(root_speed.min()),
        root_speed_max_m_s=float(root_speed.max()),
    )


def run(freeze_path):
    freeze = json.loads(freeze_path.read_bytes())
    for name, expected in freeze["bindings"]["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("input hash mismatch: "+name)
    selected = json.loads(Path(freeze["geometry"]).read_bytes())["selected"]
    lo, hi = selected["first_index"], selected["last_index"]
    joints, rows = read_bvh(Path(selected["path"]))
    crop = rows[lo:hi+1]
    poses = evaluate(joints, crop)
    root = poses["Hips"][0]
    if not np.array_equal(root, crop[:, 3:6]):
        raise ValueError("root differs from geometry screen")
    names = [side+"Sole"+part+"_Estimated" for side in ("Left","Right") for part in ("Heel","Toe")]
    points = np.stack([poses[n][0] for n in names], axis=1)
    stats = measure(root, points)
    failures = [name for name in ("longest_slow_airborne_intervals", "longest_penetration_ticks", "longest_slow_shared_sliding_intervals") if stats[name] >= 12]
    result = dict(kind="passage_hold_native_sole_audit", bindings=dict(helper_sha256=digest(Path(__file__)), freeze_sha256=digest(freeze_path)),
                  selected=selected, anchor_names=names, stats=stats, failures=failures,
                  decision="reject_native_anchor_gate" if failures else "anchor_gate_pass_only",
                  limits="Estimated anchors, not material points or measured ground contact. Fast unsupported intervals are not classified as defects. No mesh, camera or counter evaluation.")
    Path(freeze["result_path"]).write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(dict(stats=stats, failures=failures, decision=result["decision"]),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    run(parser.parse_args().freeze)
