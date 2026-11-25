"""Optimistic rigid foot/toe support envelope on native source poses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.newbee_rigid_audit import rotate
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import POSE, PRESSURE, LABELS, SEGMENTS, read_columns


# Deliberately loose local extent in metres, not a fitted foot shape.
BOUNDS = {'Foot': [(-.12,.30),(-.10,.10),(-.18,.04)],
          'Toe': [(-.05,.15),(-.10,.10),(-.08,.04)]}


def lower_surface(p, q, ticks, bounds):
    """Best possible z for each queried tick, using any nonpenetrating rigid point.

    Every point must satisfy ALL source poses. A different point may attain
    each query minimum, so this is an optimistic bound, not a contact fit.
    """
    q = q / np.linalg.norm(q,axis=1)[:,None]
    inv = q.copy(); inv[:,1:] *= -1
    up = rotate(inv,np.broadcast_to([0.,0.,1.],p.shape))
    z = p[:,2]
    result = linprog(np.zeros(3), A_ub=-up, b_ub=z+.01, bounds=bounds, method='highs')
    if result.status==2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    heights=[]
    witnesses=[]
    for tick in ticks:
        result=linprog(up[tick],A_ub=-up,b_ub=z+.01,bounds=bounds,method='highs')
        if not result.success:
            raise RuntimeError(result.message)
        if np.min(z+up@result.x)<-.010001:
            raise ValueError('invalid LP witness')
        heights.append(float(z[tick]+result.fun))
        witnesses.append(result.x.tolist())
    return dict(heights=heights,witnesses=witnesses)


def summarize(p, q, supported, bounded):
    rows=[]
    for i, side in enumerate(('Left','Right')):
        ticks=np.flatnonzero(supported[:,i]); segments={}
        if not len(ticks):
            raise ValueError('no source support ticks')
        for name in ('Foot','Toe'):
            j=SEGMENTS.index(side+name)
            segments[name]=lower_surface(p[:,j],q[:,j],ticks,BOUNDS[name] if bounded else [(None,None)]*3)
        options=[np.array(v['heights']) for v in segments.values() if v is not None]
        best=np.min(options,axis=0) if options else np.full(len(ticks),np.inf)
        missed=best>.020001
        hover=np.zeros(len(p),dtype=bool); hover[ticks]=missed
        rows.append(dict(side=side,support_ticks=len(ticks),possible_contact_ticks=int((~missed).sum()),
                         longest_impossible_hover_ticks=longest_run(hover),
                         impossible_source_indices=ticks[missed].tolist(),
                         max_best_z_m=float(best.max()) if np.isfinite(best).all() else None,
                         segments_feasible={k:v is not None for k,v in segments.items()},
                         witness_extent_m={k:np.max(np.abs(v['witnesses']),axis=0).tolist() if v is not None else None
                                           for k,v in segments.items()},
                         passes=bool((~missed).sum()>=.9*len(ticks) and longest_run(hover)<=6)))
    return rows


def run(freeze_path):
    spec=json.loads(freeze_path.read_bytes())
    for path,sha in spec['bindings']['files'].items():
        if digest(Path(path))!=sha:
            raise ValueError('input hash mismatch: '+path)
    folder=Path(spec['source']); selection=json.loads(Path(spec['source_result']).read_bytes())
    window=selection['windows'][selection['selected']['window']]; sl=slice(window['start'],window['end']+1)
    t,pose=read_columns(folder/'xsens.csv',POSE); pt,pressure=read_columns(folder/'insoles.csv',PRESSURE); lt,labels=read_columns(folder/'labels.csv',LABELS)
    if not np.array_equal(t,pt) or not np.array_equal(t,lt):
        raise ValueError('clock mismatch')
    pose=pose[sl].astype(float); pressure=pressure[sl].astype(float); labels=labels[sl]; n=len(SEGMENTS)
    p=pose[:,:n*3].reshape(-1,n,3); q=pose[:,n*3:].reshape(-1,n,4)
    supported=(labels[:,2:]=='True') & (pressure.reshape(-1,2,8).max(2)>0)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.max(np.abs(np.linalg.norm(q,axis=2)-1))>.001:
        raise ValueError('invalid native pose')
    bounded=summarize(p,q,supported,True); unbounded=summarize(p,q,supported,False)
    decision=('shape_feasibility_not_excluded' if all(r['passes'] for r in bounded) else
              'reject_bounded_rigid_surface' if all(r['passes'] for r in unbounded) else 'reject_rigid_surface')
    result=dict(kind='passage_newbee_support_bound',freeze_sha256=digest(freeze_path),frames=len(p),
                bounded=bounded,unbounded=unbounded,decision=decision,
                limits='Optimistic separate rigid foot/toe patches, fixed floor z=0, all native poses, independent pressure support labels. '
                       'Per-tick witnesses may differ and may be anatomically implausible. No skinned mesh, regional pressure assignment, sliding, or physical floor calibration. '
                       'Failure is specific to rigid patches at this floor, not a bound on arbitrary deformable skin.')
    Path(spec['result_path']).write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('freeze',type=Path)
    run(parser.parse_args().freeze)
