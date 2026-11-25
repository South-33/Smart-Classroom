"""Fixed common-anchor identifiability and cross-take transfer bound.

This is a functional-calibration feasibility test, not clinical joint truth.
The static reference is shared by both cluster poses; no pose is adjusted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.native_walk_clusters import (
    CLUSTERS, metrics, rigid_fit, transform,
)
from pipeline.passage.experiment.contact_stepping.native_walk_source import markers, read
from pipeline.passage.training.source_binding import sha256_file


def fit_center(parent, child, anchor):
    """Solve for one constant static-space displacement from a landmark proxy."""
    a, ta = parent
    b, _ = child
    matrix = (a-b).transpose(0, 2, 1).reshape(-1, 3)
    rhs = -(transform(anchor[None], parent)-transform(anchor[None], child)).reshape(-1)
    offset, _, rank, singular = np.linalg.lstsq(matrix, rhs, rcond=None)
    # RMS Euclidean per-frame perturbation <=2 mm gives this worst-case
    # displacement bound for a fixed design (not a statistical CI).
    normalized = singular / np.sqrt(len(ta))
    sensitivity = .002/normalized[-1] if rank == 3 else None
    return anchor+offset, dict(rank=int(rank), singular_values=normalized.tolist(),
                              sensitivity_bound_m=sensitivity,
                              identifiable=bool(sensitivity is not None and sensitivity <= .020))


def shared_error(parent, child, center):
    return metrics(np.linalg.norm(
        transform(center[None], parent)-transform(center[None], child), axis=-1), .020, .030)


def anatomy(static, side, joint, anchor, center):
    offset = center-anchor
    if joint == "hip":
        other = "L" if side == "R" else "R"
        axis = markers(static, [other+" GTROCH"])[0, 0]-anchor
        width = np.linalg.norm(axis)
        if width < .1:
            raise ValueError("invalid hip landmark width")
        axis /= width
        medial = float(offset @ axis)
        off_axis = float(np.linalg.norm(offset-medial*axis))
        # Broad engineering exclusion region, not a validated clinical model.
        return dict(medial_m=medial, off_axis_m=off_axis, width_m=float(width),
                    passed=bool(.020 <= medial <= width/2 and off_axis <= .050))
    displacement = float(np.linalg.norm(offset))
    return dict(displacement_m=displacement, passed=displacement <= .025)


def audit(static, walks):
    poses = [{key: rigid_fit(markers(static, labels)[0], markers(w, labels))
              for key, labels in CLUSTERS.items()} for w in walks]
    rows = {}
    for side in ("R", "L"):
        for joint, parent, child, labels in (
            ("hip", "pelvis", side+" thigh", [side+" GTROCH"]),
            ("knee", side+" thigh", side+" shank", [side+" KNEE LAT", side+" KNEE MED"]),
            ("ankle", side+" shank", side+" foot", [side+" ANKLE LAT", side+" ANKLE MED"]),
        ):
            anchor = markers(static, labels)[0].mean(axis=0)
            pairs = [(p[parent], p[child]) for p in poses]
            centers, arms = [], []
            for i in (0, 1):
                center, ident = fit_center(*pairs[i], anchor)
                centers.append(center)
                arms.append(dict(calibration_take=i+1, center_offset_m=(center-anchor).tolist(),
                                 **ident, anatomy=anatomy(static, side, joint, anchor, center),
                                 fit=shared_error(*pairs[i], center),
                                 transfer=shared_error(*pairs[1-i], center),
                                 control_transfer=shared_error(*pairs[1-i], anchor)))
            difference = float(np.linalg.norm(centers[0]-centers[1]))
            passed = difference <= .020 and all(
                a["identifiable"] and a["anatomy"]["passed"] and
                a["fit"]["passed"] and a["transfer"]["passed"] for a in arms)
            rows[side+" "+joint] = dict(arms=arms, cross_take_center_difference_m=difference,
                                        passed=passed)
    return rows


def run(freeze):
    f = json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__)) != f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path, digest in f["bindings"]["files"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("bound input differs: "+path)
    folder, reader = Path(f["source_folder"]), Path(f["reader_path"])
    static = read(folder/"static.c3d", reader)
    rows = audit(static, [read(folder/name, reader) for name in ("walk-1.c3d", "walk-2.c3d")])
    result = dict(freeze_sha256=sha256_file(freeze), bindings=f["bindings"], joints=rows,
                  decision="lower_limb_calibration_bound_pass" if all(r["passed"] for r in rows.values())
                  else "reject_walk_only_common_center_calibration")
    with Path(f["result_path"]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "bindings"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)
