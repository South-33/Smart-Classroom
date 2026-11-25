"""Frozen synthetic track audit evidence, never an anonymous runtime input.

Build verifies the full rendered source. Read verifies the accepted snapshot
and original tape, not the current render directory. Rebuild to audit changes
to source pixels, masks, or the credit algorithm.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_observations
from pipeline.passage.benchmark.settlement_trace import read_tape
from pipeline.passage.training.source_binding import sha256_file


def iou(a,b):
    a,b=np.asarray(a),np.asarray(b)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))


def audit_credit(observations, boxes):
    """Unique best visible bounding box IoU >= .5, identical to prior audit."""
    by_frame=defaultdict(dict)
    for row in boxes:
        frame=row["role"],row["source_frame"]
        actor=row["actor_id"]
        if actor in by_frame[frame]:
            raise ValueError("duplicate actor mask")
        by_frame[frame][actor]=row["bbox"]
    result=[]
    for row in observations:
        candidates=sorted(((iou(row["bbox"],box),actor) for actor,box in
                           by_frame[row["camera_role"],row["frame_index"]].items()
                           if box is not None),reverse=True)
        result.append(candidates[0][1] if candidates and candidates[0][0]>=.5 and
                      (len(candidates)==1 or candidates[0][0]>candidates[1][0]) else None)
    return result


def build(folder: Path, tape_path: Path, *, source_sha256, tape_sha256, spec_sha256):
    frames,source=mask_observations.source_rows(folder,source_sha256)
    manifest=json.loads((folder/"render-manifest.json").read_bytes())
    if manifest["spec_sha256"]!=spec_sha256:
        raise ValueError("render spec differs")
    tape=read_tape(tape_path,tape_sha256)
    expected={(r["role"],r["source_frame"],r["timestamp_ms"]) for r in frames}
    actual={(r.camera_role,r.frame_index,r.timestamp_ms) for r in tape.camera_samples}
    if expected!=actual or len(expected)!=len(tape.camera_samples):
        raise ValueError("source and tape clocks differ")
    boxes=[]
    for row in manifest["actor_masks"]:
        mask=cv2.imread(str(folder/row["path"]),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("missing actor mask")
        x,y,w,h=cv2.boundingRect(mask)
        boxes.append(dict(role=row["role"],source_frame=row["source_frame"],
                          actor_id=row["actor_id"],bbox=[x,y,x+w,y+h] if w and h else None))
    binding=dict(source_sha256=source,tape_sha256=tape_sha256,spec_sha256=spec_sha256,
                 producer_sha256=sha256_file(Path(__file__)),
                 source_reader_sha256=sha256_file(Path(mask_observations.__file__)),
                 opencv=cv2.__version__,numpy=np.__version__)
    return dict(schema_version=1,binding=binding,boxes=boxes,
                credits=audit_credit(tape.observations,boxes))


def read_snapshot(path: Path, tape_path: Path, *, expected_sha256, binding):
    """Read receipt-bound audit evidence; keep credits separate from the tape."""
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError("snapshot digest differs")
    data=json.loads(raw)
    if data["schema_version"]!=1 or data["binding"]!=binding:
        raise ValueError("snapshot provenance differs")
    tape=read_tape(tape_path,binding["tape_sha256"])
    actors={r["actor_id"] for r in data["boxes"]}
    credits=data["credits"]
    if len(credits)!=len(tape.observations) or any(c is not None and c not in actors for c in credits):
        raise ValueError("snapshot credit extent differs")
    return tape,data
