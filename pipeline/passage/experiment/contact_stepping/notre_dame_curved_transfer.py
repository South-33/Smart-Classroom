"""Transfer exact frozen sole vertices to the next numerical native stride."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.c3d_source import read_trial, stance_polarity
from pipeline.passage.experiment.contact_stepping.native_walk_clusters import rigid_fit, transform, metrics
from pipeline.passage.experiment.contact_stepping.notre_dame_curved_sole import foot, measure
from pipeline.passage.experiment.contact_stepping.notre_dame_sole import plane
from pipeline.passage.training.source_binding import sha256_file


def transfer(shape, stride, common, sign, side, plates):
    ref=np.asarray(shape["reference"],dtype=float)
    v=np.asarray(shape["vertices"],dtype=float)
    actual=foot(stride,side)
    pose=rigid_fit(ref[:3],actual[:,:3])
    cluster=metrics(np.linalg.norm(transform(ref[:3],pose)-actual[:,:3],axis=-1),.010,.015)
    toe=metrics(np.linalg.norm(transform(ref[3:],pose)-actual[:,3:],axis=-1),.020,.030)
    contact=measure(stride,pose,v,common,plates,sign)
    return dict(cluster=cluster,toe=toe,contact=contact,
                passed=bool(cluster["passed"] and toe["passed"] and contact["passed"]))


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path,digest in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=digest:
            raise ValueError("bound input differs: "+path)
    folder,reader=Path(f["source_folder"]),Path(f["reader_path"])
    stance=read_trial(folder/"eyes_closed_1.c3d",reader,"notre_dame")
    stride=read_trial(folder/"stride_2.c3d",reader,"notre_dame")
    if (not np.array_equal(stance["corners"],stride["corners"])
            or not np.array_equal(stance["origins"],stride["origins"])
            or set(stance["labels"])!=set(stride["labels"])):
        raise ValueError("source geometry or marker schema differs")
    shapes=json.loads((folder/"curved-sole-result.json").read_bytes())
    if shapes["decision"]!="curved_sole_candidate_only":
        raise ValueError("source shape did not pass")
    sign=stance_polarity(stance["vertical_force"])
    common=plane(stance["corners"])
    rows={side:transfer(shapes["feet"][side],stride,common,sign,side,plates)
          for side,plates in (("R",[1,3,4]),("L",[2,5,6]))}
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],native_frames=len(stride["xyz"]),
                feet=rows,decision="sole_transfer_pass_only" if all(r["passed"] for r in rows.values())
                else "reject_frozen_curved_sole_transfer")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="bindings"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
