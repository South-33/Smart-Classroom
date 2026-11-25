"""Optimistic consecutive-material support bound for the selected native turn."""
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
from pipeline.passage.experiment.contact_stepping.newbee_support_bound import BOUNDS


REGIONS = {'heel': {'Foot': [(-.12,.03), *BOUNDS['Foot'][1:]]},
           'forefoot': {'Foot': [(.10,.30), *BOUNDS['Foot'][1:]], 'Toe': BOUNDS['Toe']}}


def interval_bound(p, q, t, ticks, bounds):
    """Minimum max-axis XY speed of a point near floor at BOTH interval ends."""
    q = q / np.linalg.norm(q, axis=1)[:, None]
    inv = q.copy(); inv[:, 1:] *= -1
    basis = np.stack([rotate(inv, np.broadcast_to(v,p.shape)) for v in np.eye(3)], axis=1)
    z, up = p[:, 2], basis[:, 2]
    static_a = np.column_stack((-up,np.zeros(len(p))))
    static_b = z+.01
    speeds = []
    for k in ticks:
        dt = (t[k+1]-t[k])/1000
        delta = (basis[k+1,:2]-basis[k,:2])/dt
        translation = (p[k+1,:2]-p[k,:2])/dt
        a = np.vstack((static_a,np.column_stack((up[k:k+2],np.zeros(2))),
                       np.column_stack((delta,-np.ones(2))),np.column_stack((-delta,-np.ones(2)))))
        b = np.r_[static_b,.02-z[k:k+2],-translation,translation]
        result = linprog([0.,0.,0.,1.], A_ub=a,b_ub=b,bounds=[*bounds,(0,None)],method='highs')
        if result.status==2:
            speeds.append(np.inf)
            continue
        if not result.success:
            raise RuntimeError(result.message)
        if np.max(a@result.x-b)>1e-6:
            raise ValueError('invalid material-point witness')
        speeds.append(float(result.fun))
    return np.asarray(speeds)


def summarize(p,q,t,flags,side,regions):
    ticks=np.flatnonzero(flags[:-1]&flags[1:])
    if not len(ticks):
        return dict(intervals=0,passes=False)
    speeds=[]
    for name,bounds in regions.items():
        j=SEGMENTS.index(side+name)
        speeds.append(interval_bound(p[:,j],q[:,j],t,ticks,bounds))
    best=np.min(speeds,axis=0)
    missing=~np.isfinite(best)
    sliding=np.isfinite(best)&(best>.200001)
    impossible=missing|sliding
    run=np.zeros(len(t)-1,dtype=bool); run[ticks]=impossible
    return dict(intervals=len(ticks), possible=int((~impossible).sum()), missing_shared_point=int(missing.sum()),
                unavoidable_axis_slide=int(sliding.sum()), longest_impossible_intervals=longest_run(run),
                impossible_indices=ticks[impossible].tolist(), max_finite_min_axis_speed_m_s=float(best[~missing].max()) if (~missing).any() else None,
                passes=bool((~impossible).sum()>=.9*len(ticks) and longest_run(run)<=6))


def run(freeze_path):
    spec=json.loads(freeze_path.read_bytes())
    for path,sha in spec['bindings']['files'].items():
        if digest(Path(path))!=sha:
            raise ValueError('input hash mismatch: '+path)
    folder=Path(spec['source']); selection=json.loads(Path(spec['source_result']).read_bytes())
    w=selection['windows'][selection['selected']['window']]; sl=slice(w['start'],w['end']+1)
    t,pose=read_columns(folder/'xsens.csv',POSE); pt,pressure=read_columns(folder/'insoles.csv',PRESSURE); lt,labels=read_columns(folder/'labels.csv',LABELS)
    if not np.array_equal(t,pt) or not np.array_equal(t,lt):
        raise ValueError('clock mismatch')
    t=t[sl]; pose=pose[sl].astype(float); pressure=pressure[sl].astype(float).reshape(-1,2,8); labels=labels[sl]; n=len(SEGMENTS)
    p=pose[:,:n*3].reshape(-1,n,3); q=pose[:,n*3:].reshape(-1,n,4)
    supported=(labels[:,2:]=='True') & (pressure.max(2)>0)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.max(np.abs(np.linalg.norm(q,axis=2)-1))>.001:
        raise ValueError('invalid source pose')
    rows=[]
    for i,side in enumerate(('Left','Right')):
        general=summarize(p,q,t,supported[:,i],side,BOUNDS)
        regional={region:summarize(p,q,t,supported[:,i] & (pressure[:,i,channels].max(1)>=.5),side,REGIONS[region])
                  for region,channels in [('heel',slice(6,8)),('forefoot',slice(0,5))]}
        rows.append(dict(side=side,general=general,regional=regional))
    result=dict(kind='passage_newbee_support_motion_bound',freeze_sha256=digest(freeze_path),frames=len(t),rows=rows,
                decision='shape_motion_feasibility_not_excluded' if all(r['general']['passes'] for r in rows) else 'reject_rigid_material_support',
                limits='Optimistic independent rigid point per interval, all poses constrained against penetration. '
                       'L-infinity speed is a relaxation of Euclidean speed; local extent generous. Strong regional pressure is diagnostic only. '
                       'No fixed anatomical shape, slip-free contact, floor calibration or time synchronization established.')
    Path(spec['result_path']).write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('freeze',type=Path)
    run(parser.parse_args().freeze)
