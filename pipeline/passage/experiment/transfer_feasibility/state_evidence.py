"""Compact immutable evidence for decoder-only state replays.

Capture after normal source verification. Replays bind the captured bytes,
not the current RGB source. Never use this to authorize new pixel measurements.
Anonymous prediction and privileged synthetic supervision are separate files.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import observable_ground_state as ground
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v


def capture(cohort,scene,spec,fitted):
    data=cohort.observations(scene)
    rows=v.observation_index(data,scene.source.fps)
    pred,selected=ground.infer(fitted,ground.describe(data,rows,spec['cameras']))
    # Supervision is opened only after anonymous predictions are formed.
    credits=cohort.audit(scene,data)['credits']
    y,admit=ground.targets(data,rows,credits,spec['actors'])
    ids=ground.exact_admission(rows,y,admit)
    exact,_=joint.state_measurements(rows,credits,spec['actors'],ids)
    binding=dict(key=list(scene.key),source_sha256=scene.source.source_sha256,
                 observation_binding=data['binding'],fps=scene.source.fps,
                 frames=len(data['rows']))
    observed=dict(schema=1,binding=binding,rows=rows,positions=pred.tolist(),
                  selected=selected.tolist())
    audit=dict(schema=1,binding=binding,credits=credits,targets=y.tolist(),
               canonical=admit.tolist(),ids=ids,exact=[exact[i].tolist() for i in ids],
               truth=cohort.truth(scene))
    return observed,audit


def write(path,payload):
    raw=(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')
    with Path(path).open('xb') as handle:handle.write(raw)
    return hashlib.sha256(raw).hexdigest()


def read(path,digest):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('state evidence digest differs')
    payload=json.loads(raw)
    if payload['schema']!=1:raise ValueError('state evidence schema differs')
    return payload


def observation(payload):
    rows=payload['rows'];n=len(rows)
    p=np.asarray(payload['positions'],np.float64);selected=np.asarray(payload['selected'],bool)
    b=payload['binding'];fps=b['fps'];frames=b['frames']
    if (not np.isfinite(fps) or fps<=0 or frames<=0 or frames%2 or
            p.shape!=(n,2) or not np.isfinite(p).all() or selected.shape!=(n,) or
            [r['index'] for r in rows]!=list(range(n)) or
            any(r['camera_role'] not in ('inside','outside') or
                not isinstance(r['frame_index'],int) or not 0<=r['frame_index']<frames//2 for r in rows)):
        raise ValueError('state observation extent differs')
    return rows,p,selected,1000/fps


def supervision(observed,audit):
    if observed['binding']!=audit['binding']:raise ValueError('state supervision binding differs')
    rows,_,_,_=observation(observed);n=len(rows)
    y=np.asarray(audit['targets'],np.float64);admit=np.asarray(audit['canonical'],bool)
    ids=audit['ids'];p=np.asarray(audit['exact'],np.float64)
    if (y.shape!=(n,2) or admit.shape!=(n,) or len(audit['credits'])!=n or
            not np.isfinite(y).all() or ids!=ground.exact_admission(rows,y,admit) or
            p.shape!=(len(ids),2) or not np.array_equal(p,y[ids])):
        raise ValueError('state supervision extent differs')
    side=[None]*n
    for i,q in zip(ids,p,strict=True):side[i]='inside' if q[1]>0 else 'outside'
    return ids,dict(zip(ids,p,strict=True)),side,audit['credits'],audit['truth'],y,admit
