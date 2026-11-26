"""Capacity of joint trajectory fitting at a consumed counterflow join.

Keep the existing row polygons, per-edge motion observations and speed.
Only the fragment boundary becomes a constrained, unmeasured motion link.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    coherent_region_motion as coherent, ground_region_capacity as region,
    joint_episode_association as joint, relative_ground_motion as relative,
    state_evidence as tape, surface_height_capacity as height, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def fit_join(g,h,b,side,rows,dt,lookup,mode):
    """The inter-fragment gap has no displacement target, only speed."""
    sequence=g+h
    edges=list(zip(sequence,sequence[1:]))
    measured=[None if (i,j)==(g[-1],h[0]) else lookup[i,j][mode] for i,j in edges]
    known=np.asarray([x is not None for x in measured],bool)
    delta=np.asarray([x['delta'] if x is not None else [0.,0.] for x in measured])
    limits=np.asarray([joint.SPEED*(rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000
                       for i,j in edges])
    if np.any(limits<=0):raise ValueError('nonchronological join')
    p,stats=coherent.fit(b[sequence],[side[i] for i in sequence],delta,known,limits,24000)
    if p is None:return dict(strict=False,measured=int(known.sum()),**stats)
    shift={i:q for i,q in zip(sequence,p-p[0],strict=True)}
    if not len(region.run_region(sequence,shift,b,side)):
        raise ValueError('joint fit lacks strict translation region')
    if np.any(np.linalg.norm(np.diff(p,axis=0),axis=1)>limits+1e-8):
        raise ValueError('joint fit exceeds speed')
    gap=float(np.linalg.norm(p[len(g)]-p[len(g)-1]))
    return dict(strict=True,measured=int(known.sum()),join_displacement_m=gap,
                join_limit_m=float(limits[len(g)-1]),**stats)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(name):return json.loads(Path(f[name]).read_bytes())
    prior=load('dense_raw')
    key=tuple(f['scene'])
    case=next(c for c in prior['cases'] if tuple(c['key'])==key)
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    s=next(s for s in co.scenes if s.key==key)
    cv2.setNumThreads(1)
    data=co.observations(s);credit=co.audit(s,data);variants,_=v.variants(s,data,credit)
    worker=Path(next(p for p in case['worker_files'] if p.endswith('/result.json'))).parent
    if any(files.get(p)!=h for p,h in case['worker_files'].items()):
        raise ValueError('worker binding differs')
    old=next(p for c in load('material_raw')['cases'] if tuple(c['key'])==key
             for p in c['worker_files'] if p.endswith('/result.json'))
    meta=json.loads((worker/'result.json').read_bytes())
    hits=height.read_hits(worker,meta,*variants['visible_exact'],json.loads(Path(old).read_bytes()))
    specpath=next(c['spec_path'] for c in load('cohort')['rows'] if tuple(c['key'])==key)
    spec=json.loads(Path(specpath).read_bytes())
    obs,aud=[tape.read(Path(p),files[p]) for p in f['tapes']['/'.join(key)]]
    rows=v.observation_index(data,s.source.fps)
    if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:
        raise ValueError('tape differs')
    _,_,_,dt=tape.observation(obs)
    ids,exact,side,credits,_,_,_=tape.supervision(obs,aud)
    groups=relative.runs(ids,rows,credits,side,dt)
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
    b=region.bounds(data,rows,spec['cameras'])+load('region_raw')['expansion']
    radius=np.asarray(load('height_raw')['radius'])
    for i in ids:
        r=rows[i];role=r['camera_role'];p,z=hits[role,r['frame_index'],credits[i][0]]
        mask=unpack(data['masks'][i],shape).ravel();keep=mask[p]
        if keep.sum()<10 or keep.sum()<.2*mask.sum():raise ValueError('height support differs')
        bound=height.height_support(p[keep],z[keep],shape,cal[role],radius,'height')
        if bound is None:raise ValueError('height support empty')
        b[i]=bound
    motion=next(c for c in load('relative_raw')['cases'] if tuple(c['key'])==key)
    lookup={tuple(x['edge']):dict(x['values']) for x in motion['pairs']}
    for x in case['measurement']['pairs']:
        lookup[tuple(x['edge'])]['flow_region_depth']=x['values']['flow_region_depth']
    controls={'flow_region_depth':case['region_flow'],**case['controls']}
    target=tuple(f['target_link'])
    pairs=[(i,j) for i,g in enumerate(groups) for j,h in enumerate(groups)
           if (i==target[0] or j==target[1])
           and 0<(rows[h[0]]['frame_index']-rows[g[-1]]['frame_index'])*dt<joint.HORIZON_MS]
    if pairs!=[tuple(p) for p in f['incident_pairs']]:raise ValueError('incident pair scope differs')
    out=Path(f['result_path']).parent
    results=[]
    for i,j in pairs:
        g,h=groups[i],groups[j]
        a=dict(edge=[i,j],same_owner=credits[g[0]][0]==credits[h[0]][0],
               gap_ms=(rows[h[0]]['frame_index']-rows[g[-1]]['frame_index'])*dt,
               exact_gap_m=float(np.linalg.norm(exact[h[0]]-exact[g[-1]])),arms={})
        for mode,control in controls.items():
            if control['fits'][i]['rows']!=g or control['fits'][j]['rows']!=h:
                raise ValueError('prior run boundaries differ')
            checkpoint=out/f'{i}-{j}-{mode}.json'
            if checkpoint.exists():
                saved=json.loads(checkpoint.read_bytes())
                if saved['freeze_sha256']!=digest:raise ValueError('checkpoint differs')
                r=saved['arm']
            else:
                r=fit_join(g,h,b,side,rows,dt,lookup,mode)
                base=control['fits'][i]['objective']+control['fits'][j]['objective']
                r['separate_objective_m2']=base
                r['additional_objective_m2']=r['objective']-base if r['strict'] else None
                publish(checkpoint,dict(freeze_sha256=digest,arm=r))
            a['arms'][mode]=r
            print((i,j),mode,r['strict'],r.get('additional_objective_m2'),flush=True)
        results.append(a)
    decisive=next(a for a in results if tuple(a['edge'])==target)
    gate=all(a['strict'] for a in decisive['arms'].values())
    summary=dict(target=decisive,incident_pairs=len(pairs),strict_pairs={
        mode:sum(a['arms'][mode]['strict'] for a in results) for mode in controls})
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,cases=results,gate=gate,
        decision='joint_link_capacity_qualified' if gate else 'joint_link_capacity_unqualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
