"""Static-calibrated rigid segment feasibility, not anatomical or sole truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.native_walk_source import markers, read
from pipeline.passage.training.source_binding import sha256_file


CLUSTERS = {
    "head": ["HEAD ANT", "R HEAD", "L HEAD"],
    "thorax": ["C7", "STERNUM", "R BACK", "L BACK"],
    "pelvis": ["R ILIAC", "SACRUM", "L ILIAC"],
}
# Surface attachment proxies, not measured joint centers. The waist proxy is
# midway between the sacral marker and the two inferior scapular landmarks.
ANCHORS = [("thorax", "head", ["C7"], True),
           ("pelvis", "thorax", ["SACRUM", "SACRUM", "R BACK", "L BACK"], False)]
for side in ("R", "L"):
    def names(*suffixes):
        return [side + " " + s for s in suffixes]

    wrist = names("WIRST LAT", "WRITS MED") if side == "R" else names("WRIST LAT", "WIRST MED")
    upper, fore, thigh, shank, foot = (side + " " + s for s in
                                       ("upper", "fore", "thigh", "shank", "foot"))
    CLUSTERS.update({
        upper: names("HUM PROX", "HUM ANT", "HUM POST"),
        fore: names("FOREARM") + wrist,
        thigh: names("THIGH  1" if side == "R" else "THIGH 1", "THIGH 2", "THIGH 3", "THIGH 4"),
        shank: names("SHANK 1", "SHANK 2", "SHANK 3", "SHANK 4"),
        foot: names("HEEL", "FOOT LAT", "FOOT MED"),
    })
    ANCHORS.extend([
        ("thorax", upper, names("ACROMION"), True),
        (upper, fore, names("ELBOW LAT", "ELBOW MED"), True),
        ("pelvis", thigh, names("GTROCH"), True),
        (thigh, shank, names("KNEE LAT", "KNEE MED"), False),
        (shank, foot, names("ANKLE LAT", "ANKLE MED"), False),
    ])


def rigid_fit(reference, observed):
    """Proper rigid least squares, row-vector convention; no scale or reflection."""
    reference = np.asarray(reference, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if (reference.ndim != 2 or reference.shape[1] != 3 or len(reference) < 3
            or observed.ndim != 3 or observed.shape[1:] != reference.shape
            or not len(observed) or not np.isfinite(reference).all()
            or not np.isfinite(observed).all()):
        raise ValueError("invalid cluster arrays")
    a = reference - reference.mean(axis=0)
    b = observed - observed.mean(axis=1, keepdims=True)
    # A nearly collinear cluster cannot constrain the 3D rotation.
    if (np.linalg.svd(a, compute_uv=False)[1] < .005
            or (np.linalg.svd(b, compute_uv=False)[:, 1] < .005).any()):
        raise ValueError("degenerate marker cluster")
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.broadcast_to(np.eye(3), u.shape).copy()
    correction[:, 2, 2] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    translation = observed.mean(axis=1) - reference.mean(axis=0) @ rotation
    return rotation, translation


def transform(points, pose):
    rotation, translation = pose
    return points @ rotation + translation[:, None, :]


def metrics(errors, p95_limit, max_limit):
    errors = np.asarray(errors, dtype=float)
    if not errors.size or not np.isfinite(errors).all():
        raise ValueError("invalid error samples")
    p95, worst = float(np.quantile(errors, .95)), float(errors.max())
    return dict(p95_m=p95, max_m=worst, rms_m=float(np.sqrt(np.mean(errors**2))),
                worst_sample=list(map(int, np.unravel_index(errors.argmax(), errors.shape))),
                passed=p95 <= p95_limit and worst <= max_limit)


def audit(static, observed):
    poses, clusters, anchors = {}, {}, {}
    for name, labels in CLUSTERS.items():
        ref = markers(static, labels)[0]
        actual = markers(observed, labels)
        pose = rigid_fit(ref, actual)
        poses[name] = pose
        clusters[name] = metrics(np.linalg.norm(transform(ref, pose) - actual, axis=-1), .010, .015)
    for parent, child, labels, visible in ANCHORS:
        anchor = markers(static, labels)[0].mean(axis=0, keepdims=True)
        a, b = (transform(anchor, poses[name])[:, 0] for name in (parent, child))
        key = parent + "/" + child
        row = dict(shared=metrics(np.linalg.norm(a-b, axis=-1), .020, .030))
        if visible:
            measured = markers(observed, labels).mean(axis=1)
            row["parent_to_marker"] = metrics(np.linalg.norm(a-measured, axis=-1), .020, .030)
            row["child_to_marker"] = metrics(np.linalg.norm(b-measured, axis=-1), .020, .030)
        anchors[key] = row
    # Hand extent is measured, but its independent rigid orientation is not.
    hands = {}
    for side in ("R", "L"):
        label = [side+" HAND"]
        ref = markers(static, label)[0]
        error = transform(ref, poses[side+" fore"]) - markers(observed, label)
        hands[side] = metrics(np.linalg.norm(error, axis=-1), .020, .030)
    passed = (all(row["passed"] for row in clusters.values())
              and all(m["passed"] for row in anchors.values() for m in row.values())
              and all(row["passed"] for row in hands.values()))
    return dict(frames=len(observed["xyz"]), clusters=clusters, anchors=anchors,
                fixed_hand_proxy=hands, passed=passed)


def run(freeze):
    f = json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__)) != f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path, digest in f["bindings"]["files"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("bound input differs: " + path)
    folder, reader = Path(f["source_folder"]), Path(f["reader_path"])
    static = read(folder/"static.c3d", reader)
    rows = {name: audit(static, read(folder/name, reader))
            for name in ("static.c3d", "walk-1.c3d", "walk-2.c3d")}
    result = dict(freeze_sha256=sha256_file(freeze), bindings=f["bindings"], trials=rows,
                  decision="rigid_surface_candidate_only" if all(r["passed"] for r in rows.values())
                  else "reject_fixed_rigid_surface")
    with Path(f["result_path"]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for name, row in rows.items():
        print(name, "passed", row["passed"])
        for group in ("clusters", "fixed_hand_proxy"):
            for key, metric in row[group].items():
                if not metric["passed"]:
                    print(group, key, metric)
        for key, metrics_by_anchor in row["anchors"].items():
            for name, metric in metrics_by_anchor.items():
                if not metric["passed"]:
                    print(key, name, metric)
    print(result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)
