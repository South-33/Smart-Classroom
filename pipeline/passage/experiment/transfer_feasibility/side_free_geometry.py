"""Isolate removal of the exact physical-side plane on dense training cases.

The exact-height regions, flow scale, admission and original runs are fixed.
Only unambiguous geometric sides enter event readout.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    adaptive_body_scale_cohort as cohort, coherent_region_motion as coherent,
    correlated_row_motion as model, correlated_row_solver as solver,
    correlated_transfer as transfer, ground_region_capacity as region,
    joint_episode_association as joint,
)
from pipeline.passage.training.source_binding import sha256_file


MODE='flow_region_depth'


def geometry(bounds):
    """The existing row constraints, excluding only the signed side plane."""
    normals=np.vstack((region.NORMALS,[[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]))
    planes=np.broadcast_to(normals,(len(bounds),len(normals),2)).copy()
    rhs=np.column_stack((bounds,np.broadcast_to([4.,4.,8.,1.8],(len(bounds),4))))
    def polygons(limits):
        out=[]
        for nn,hh in zip(planes,limits,strict=True):
            p=region.FLOOR
            for n,h in zip(nn,hh,strict=True):p=region.clip(p,n,h)
            out.append(p)
        return out
    return planes,rhs,polygons(rhs),polygons(rhs-coherent.MARGIN)


def states_from_geometry(e):
    states=[None]*len(e['rows'])
    for i in map(int,e['exact']):
        poly=region.region(np.asarray(e['bounds'][i]))
        if len(poly):
            states[i]='inside' if poly[:,1].min()>0 else 'outside' if poly[:,1].max()<0 else None
    return states


def readout(paths,e,states):
    groups=[[i for k in p for i in e['groups'][k] if states[i] is not None] for p in paths]
    return joint.score(joint.transitions(groups,e['rows'],states,e['dt']),e['truth'],e['credits'])


def evaluate(e,pairs,scale,cal):
    prepared=model.prepare(e,pairs,MODE)
    _,control,_=solver.settle_certified(prepared,scale,cal,False)
    ids=sorted(prepared['compact'],key=prepared['compact'].get)
    prepared['geometry']=geometry(np.asarray(e['bounds'])[ids])
    # pc.settle requires complete side values for its diagnostic score.
    # Only its certified partition is used; event readout below skips unknowns.
    result,score,info=solver.settle_certified(prepared,scale,cal,False)
    states=states_from_geometry(e)
    actual=dict(score)
    if score['scored']:
        actual.update(readout(score['paths'],e,states))
    definite=sum(states[i] is not None for i in ids)
    wrong=sum(states[i] is not None and states[i]!=e['side'][i] for i in ids)
    return dict(control=control,result=result,score=actual,solver=info,
                census=dict(rows=len(ids),definite=definite,wrong=wrong))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    acq=load('evidence_raw');material=load('material_raw');trained=load('calibration_raw')
    if not trained['gate'] or trained['mode']!=MODE or trained['coupled']:raise ValueError('control differs')
    controls={tuple(c['key']):c['side']['control'] for c in load('prior_raw')['cases']}
    evidence={tuple(c['key']):c for c in acq['cases']}
    measured={tuple(c['key']):c for c in material['scene_receipts']}
    expected={(k,t) for k in ('continuation-00','continuation-02')
              for t in ('negative','positive','counterflow')}
    if set(evidence)!=expected or set(measured)!=expected or set(controls)!=expected:
        raise ValueError('scope differs')
    cases=[];out=Path(f['result_path']).parent
    for key in sorted(expected,key=lambda k:({'negative':0,'counterflow':1,'positive':2}[k[1]],k[0])):
        a=evidence[key];m=measured[key]
        if files[a['evidence_path']]!=a['evidence_sha256'] or files[m['path']]!=m['sha256']:
            raise ValueError('evidence binding differs')
        e=json.loads(Path(a['evidence_path']).read_bytes())
        if tuple(e['key'])!=key or e['layout_sha256']!=a['layout_sha256']:raise ValueError('source differs')
        pairs=json.loads(Path(m['path']).read_bytes())['pairs']
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest or tuple(c['key'])!=key:raise ValueError('checkpoint differs')
        else:
            c=dict(key=key,freeze_sha256=digest,**evaluate(e,pairs,trained['scale'],trained['calibration']))
            if not cohort.control_matches(c['control'],controls[key]):raise ValueError('control replay differs')
            publish(checkpoint,c)
        cases.append(dict(key=key,score=c['score'],census=c['census'],
            target_supported=c['result']['target_supported'],unresolved=c['result']['unresolved_paths'],
            paths=len(c['result']['paths']),partitions=len(c['result']['partitions']),
            checkpoint=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        print(key,c['score'],flush=True)
    scored=[c['score'] for c in cases if c['score']['scored']]
    scores={k:{n:sum(s[k][n] for s in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    gate=len(cases)==6 and all(transfer.passes(c['score'],c['key'][1]) for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        cases=cases,scores=scores,gate=gate,decision='side_plane_removal_qualified' if gate
        else 'side_plane_removal_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
