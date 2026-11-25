"""Native complete-trial screen for instrumented 90-degree walking turns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings, digest, placements
from pipeline.passage.training.classroom_scene import reference_classroom


MARKERS = "LASI RASI LPSI RPSI LHJC RHJC LKJC RKJC LAJC RAJC LHEE RHE LTOE RTOE C7 T10 STRN LSHO RSHO LELB RELB LFIN RFIN LFHD RFHD LBHD RBHD".split()


def valid_rows(a, n):
    if a.shape != (n, 5):
        return np.zeros(n, dtype=bool)
    return np.isfinite(a).all(1) & (a[:, 3] >= 0) & (np.abs(a[:, :3]) < 20).all(1)


def screen(root, scene, fps):
    rows = []
    for yaw in range(0, 360, 15):
        t = np.deg2rad(yaw)
        xy = root[:, :2] @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        y = xy[:, 1] - xy[:, 1].min()
        if min(y[0], y[-1]) < .55:
            continue
        pilot = np.column_stack((xy[:, 0], y-.25))
        if len(crossings(pilot, fps)) != 2:
            continue
        arms = placements(np.column_stack((xy[:, 0], root[:, 2], -xy[:, 1])), scene, fps)
        passed = (all(a["contained"] and a["clearance_m"] >= .20 for a in arms)
                  and [len(a["events"]) for a in arms] == [2, 2, 0]
                  and arms[0]["return_gap_s"] <= 1.3 and arms[0]["crossing_dx_m"] >= .25)
        rows.append(dict(yaw_deg=yaw, pass_geometry=bool(passed), arms=arms))
    return rows


def force_summary(force, cop, start, stop):
    f, c = force[start:stop], cop[start:stop]
    loaded = f >= 20
    valid = np.isfinite(c).all(2) & (np.abs(c) < 20).all(2)
    active = loaded & valid
    return dict(samples=len(f), loaded_samples=int(loaded.any(1).sum()),
                valid_cop_samples=int(active.any(1).sum()),
                loaded_plate_counts=loaded.sum(0).tolist(),
                valid_loaded_cop_z_range_m=[float(c[active, 2].min()),float(c[active, 2].max())] if active.any() else None)


def read_trials(source):
    """Validate actual source arrays, without geometry or model scores."""
    import scipy
    from scipy.io import loadmat

    if scipy.__version__ != "1.18.1" or np.__version__ != "2.5.4":
        raise ValueError("unexpected reader environment")
    required = ["FRAME_RATE","ANALOG_VIDEO_FRAME_RATIO","PelvisCOM", *MARKERS]
    required += [prefix+str(j) for prefix in ("GRFz","COP") for j in range(1,9)]
    optional = ["GRF"+str(j) for j in range(1,9)]
    d = loadmat(source, simplify_cells=True, variable_names=required+optional)
    return validate_trials(d, required, optional)


def validate_trials(d, required, optional):
    missing = sorted(set(required)-d.keys())
    if missing:
        raise ValueError("missing source fields: "+", ".join(missing))
    count = len(d["PelvisCOM"])
    if not count or any(len(d[k]) != count for k in required+optional if k in d):
        raise ValueError("source trial count mismatch")
    trials = []
    for i, root in enumerate(d["PelvisCOM"]):
        n = len(root)
        fps, ratio = int(d["FRAME_RATE"][i]), int(d["ANALOG_VIDEO_FRAME_RATIO"][i])
        if (fps,ratio) != (100,10):
            raise ValueError("unexpected native rates")
        invalid = {k: int((~valid_rows(d[k][i],n)).sum()) for k in MARKERS}
        invalid = {k:v for k,v in invalid.items() if v}
        raw = np.stack([d["GRFz"+str(j)][i] for j in range(1,9)],axis=1)
        f = -raw
        cop = np.stack([d["COP"+str(j)][i] for j in range(1,9)],axis=1)
        if f.shape != (n*ratio,8) or cop.shape != (n*ratio,8,3) or not np.isfinite(f).all():
            raise ValueError("invalid force/marker extent")
        for j in range(1,9):
            key = "GRF"+str(j)
            if key not in d:
                continue
            processed = d[key][i][:,2]
            active = processed >= 20
            if processed.shape != (len(f),) or not np.isfinite(processed).all() or not np.allclose(processed[active],f[active,j-1],atol=1e-3):
                raise ValueError("unexpected processed/raw vertical force sign")
        trials.append((root, fps, ratio, invalid, f, cop))
    return trials, [k for k in optional if k in d]


def inspect_source(source):
    trials, processed = read_trials(source)
    return dict(kind="passage_source_preflight", source_sha256=digest(Path(source)),
                processed_force_fields=processed, trials=[
                    dict(trial=i+1, frames=len(root), fps=fps, force_hz=fps*ratio,
                         root_valid=bool(valid_rows(root,len(root)).all()),
                         invalid_marker_ticks=invalid, force_samples=len(f))
                    for i,(root,fps,ratio,invalid,f,cop) in enumerate(trials)])


def run(freeze_path):
    spec = json.loads(freeze_path.read_bytes())
    for name, expected in spec["bindings"]["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("input hash mismatch: " + name)
    data, _ = read_trials(spec["source"])
    scene, _ = reference_classroom()
    trials = []
    for i, (root, fps, ratio, invalid, f, cop) in enumerate(data):
        n = len(root)
        rows = screen(root[:,:3],scene,fps) if valid_rows(root,n).all() else []
        for row in rows:
            if row["pass_geometry"]:
                events = row["arms"][1]["events"]
                lo = int(np.floor(events[0]["time_s"]*fps*ratio))
                hi = int(np.ceil(events[1]["time_s"]*fps*ratio))+1
                row["crossing_interval_force"] = force_summary(f,cop,lo,hi)
        trials.append(dict(trial=i+1,frames=n,invalid_marker_ticks=invalid,
                           force=force_summary(f,cop,0,len(f)),rows=rows))
    eligible = [(t,r) for t in trials for r in t["rows"] if r["pass_geometry"] and not t["invalid_marker_ticks"]
                and r["crossing_interval_force"]["valid_cop_samples"] >= .9*r["crossing_interval_force"]["samples"]]
    selected = dict(trial=eligible[0][0]["trial"], **eligible[0][1]) if eligible else None
    result = dict(kind="passage_kawabata_native_turn_screen",freeze_sha256=digest(freeze_path),
                  trials=trials,selected=selected,decision="source_candidate_only" if selected else "reject_pilot",
                  limits="Pelvis COM proxy, not full body clearance; array clock alignment inferred from matching native rates and lengths, not verified absolute trigger; force plate loading and COP are not per-foot contact or mesh qualification.")
    Path(spec["result_path"]).write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(dict(decision=result["decision"],selected=selected,trials=[dict(trial=t["trial"],frames=t["frames"],invalid_marker_ticks=t["invalid_marker_ticks"],candidates=len(t["rows"]),passes=sum(r["pass_geometry"] for r in t["rows"]),force=t["force"]) for t in trials]),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze",type=Path,nargs="?")
    parser.add_argument("--inspect-source",type=Path)
    args = parser.parse_args()
    if bool(args.freeze) == bool(args.inspect_source):
        parser.error("provide either a freeze receipt or --inspect-source")
    if args.inspect_source:
        print(json.dumps(inspect_source(args.inspect_source),indent=2))
    else:
        run(args.freeze)
