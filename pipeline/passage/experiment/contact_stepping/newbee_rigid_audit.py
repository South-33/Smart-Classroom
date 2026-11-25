"""Check fixed-offset reconstruction of the selected native Xsens turn.

This is a representation feasibility check, not a floor/contact measurement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import POSE, SEGMENTS, read_columns


LINKS = [("Pelvis", "L5"), ("L5", "L3"), ("L3", "T12"), ("T12", "T8"),
         ("T8", "Neck"), ("Neck", "Head")]
for side in ("Right", "Left"):
    LINKS.extend([("T8", side+"Shoulder"), (side+"Shoulder", side+"UpperArm"),
                  (side+"UpperArm", side+"ForeArm"), (side+"ForeArm", side+"Hand"),
                  ("Pelvis", side+"UpperLeg"), (side+"UpperLeg", side+"LowerLeg"),
                  (side+"LowerLeg", side+"Foot"), (side+"Foot", side+"Toe")])


def rotate(q, v):
    """Active rotation by normalized scalar-first quaternion."""
    cross = 2*np.cross(q[..., 1:], v)
    return v + q[..., :1]*cross + np.cross(q[..., 1:], cross)


def measure(p, q):
    if (p.ndim != 3 or p.shape[1:] != (len(SEGMENTS), 3)
            or q.shape != (*p.shape[:2], 4) or len(p) < 2
            or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError("invalid segment array")
    norms = np.linalg.norm(q, axis=-1)
    max_norm_error = float(np.max(np.abs(norms-1)))
    if max_norm_error > .001:
        return dict(max_quaternion_norm_error=max_norm_error, links=[], decision="reject_rigid_representation")
    q = q / norms[..., None]
    rows = []
    for parent, child in LINKS:
        i, j = SEGMENTS.index(parent), SEGMENTS.index(child)
        inv = q[0, i].copy()
        inv[1:] *= -1
        offset = rotate(inv, p[0, j]-p[0, i])
        error = np.linalg.norm(p[:, i]+rotate(q[:, i], offset)-p[:, j], axis=1)
        rows.append(dict(parent=parent, child=child, offset_m=offset.tolist(),
                         max_error_m=float(error.max()), rms_error_m=float(np.sqrt(np.mean(error**2))),
                         pass_fixed_offset=bool(error.max() <= .002)))
    return dict(max_quaternion_norm_error=max_norm_error, links=rows,
                decision="fixed_offsets_candidate" if all(r["pass_fixed_offset"] for r in rows)
                else "reject_rigid_representation")


def run(freeze_path):
    freeze = json.loads(freeze_path.read_bytes())
    for name, expected in freeze["bindings"]["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("input hash mismatch: " + name)
    selection = json.loads(Path(freeze["source_result"]).read_bytes())
    window = selection["windows"][selection["selected"]["window"]]
    t, pose = read_columns(Path(freeze["source"])/"xsens.csv", POSE)
    lo, hi = window["start"], window["end"]+1
    t, pose = t[lo:hi], pose[lo:hi].astype(float)
    n = len(SEGMENTS)
    result = dict(kind="passage_newbee_rigid_audit", freeze_sha256=digest(freeze_path),
                  first_row=lo, last_row=hi-1, frames=len(t), duration_ms=float(t[-1]-t[0]),
                  **measure(pose[:, :n*3].reshape(-1,n,3), pose[:, n*3:].reshape(-1,n,4)),
                  limits="Native segment origins only; no independent position truth, floor, sole or mesh test. "
                         "The 2mm gate tests the stated hierarchy with first-frame fixed offsets, not motion validity.")
    Path(freeze["result_path"]).write_bytes((json.dumps(result, indent=2)+"\n").encode())
    print(json.dumps(dict(decision=result["decision"], max_quaternion_norm_error=result["max_quaternion_norm_error"],
                          links=len(result["links"]), failures=[r for r in result["links"] if not r["pass_fixed_offset"]],
                          max_error_m=max((r["max_error_m"] for r in result["links"]),default=None)),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    run(parser.parse_args().freeze)
