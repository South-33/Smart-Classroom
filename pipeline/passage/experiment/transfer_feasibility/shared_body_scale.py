"""Training-only capacity of exact normalized surface heights with unknown scale.

Each complete path shares one metric body height. Point scales provide
feasible cost witnesses; interval relaxations provide lower bounds, including
the scales not sampled. No truth height is used to select a candidate scale.
Exact surface correspondence, run membership, admission, side and the old
metric flow measurements remain privileged in this capacity test.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_row_motion as model, correlated_row_solver as solver,
    ground_region_capacity as region, observable_ground_state as ground,
    path_continuity as pc, relative_ground_motion as relative,
    surface_height_capacity as height, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


MODE='flow_region_depth'
GAP=.05
BINS=4


def ray_data(pixels,normalized,shape,cal):
    _,w=shape;origin,f,r,u,c,k=cal
    xy=np.column_stack((pixels%w,pixels//w)).astype(np.float64)+.5
    q=(xy-c)/k
    rays=f+q[:,0,None]*r-q[:,1,None]*u
    return normalized,rays,origin


def quantile_upper(upper,always,cap):
    """Bound the valid-pixel interpolated quantile before applying the floor.

    Replace potentially absent pixels by a maximum over all pixel bounds.
    Deleting these maxima cannot increase the interpolated quantile. Clip
    only the final directional bound: clipping individual samples before
    interpolation can cut away feasible positions.
    """
    upper=upper.copy()
    upper[~always]=np.maximum(upper.max(axis=0),cap)
    return np.minimum(np.quantile(upper,region.PIXEL_QUANTILE,axis=0),cap)+1e-9


def interval_support(data,lo,hi,radius):
    """Outer bound of height_support over every body scale in [lo,hi].

    Pixels which can be invalid at some scale contribute a global maximum:
    dropping invalid pixels from the actual quantile can only lower its rank.
    Max band radius and ray endpoints bound each valid pixel's support.
    """
    z,rays,origin=data
    a=np.minimum(z*lo,z*hi);b=np.maximum(z*lo,z*hi)
    if np.any(a<height.EDGES[0]) or np.any(b>height.EDGES[-1]):
        # Outside the qualified height range: no restrictive geometry.
        return (region.FLOOR@region.NORMALS.T).max(0)
    low_band=np.clip(np.searchsorted(height.EDGES,a,side='right')-1,0,len(radius)-1)
    high_band=np.clip(np.searchsorted(height.EDGES,b,side='right')-1,0,len(radius)-1)
    rr=np.max(np.where((np.arange(len(radius))[None,:]>=low_band[:,None])&
        (np.arange(len(radius))[None,:]<=high_band[:,None]),radius[None,:],-np.inf),axis=1)
    dz=rays[:,2];flat=np.abs(dz)<1e-12;safe=np.where(flat,1.,dz)
    t0=(a-origin[2])/safe;t1=(b-origin[2])/safe
    pad=.001/np.abs(safe)
    tmin=np.minimum(t0,t1);tmax=np.maximum(t0,t1)
    always=(tmin+pad>=0)&(tmax-pad<=region.RANGE)
    low=np.maximum(0,tmin-pad);high=np.minimum(region.RANGE,tmax+pad)
    always[flat]=(a[flat]-.001<=origin[2])&(b[flat]+.001>=origin[2])&(
        b[flat]-.001<=origin[2])&(a[flat]+.001>=origin[2])
    low[flat]=0;high[flat]=region.RANGE
    x=origin[:2]+low[:,None]*rays[:,:2];y=origin[:2]+high[:,None]*rays[:,:2]
    cap=(region.FLOOR@region.NORMALS.T).max(0)
    upper=np.maximum(x@region.NORMALS.T,y@region.NORMALS.T)+rr[:,None]
    return quantile_upper(upper,always,cap)


def point_support(row,scale,radius,coarse):
    pixels,z,shape,cal=row
    zz=z*scale
    if np.any(zz<height.EDGES[0]) or np.any(zz>height.EDGES[-1]):
        return None
    xyz=np.column_stack((np.zeros((len(z),2)),zz))
    result=height.height_support(pixels,xyz,shape,cal,radius,'height')
    return result if result is not None else coarse


def bound_matrix(item,radius,lo,hi=None):
    b=item['coarse'].copy()
    for i,row in item['samples'].items():
        if hi is None:
            x=point_support(row,lo,radius,b[i])
            if x is None:
                # A point outside the measurement range is not a witness.
                return None
        else:x=interval_support(item['rays'][i],lo,hi,radius)
        b[i]=x
    return b


def path_index(result):
    return {tuple(p['path']):p for p in result['paths']}


def combine(item,lowers,uppers,cal):
    """Certify a cover against all scale intervals, not just grid points."""
    e=item['e'];groups=e['groups'];rows=e['rows'];dt=e['dt']
    paths=list(pc.path_candidates(groups,rows,dt));available={};records=[]
    for p in paths:
        low=[r[p] for r in lowers];up=[r[p] for r in uppers]
        possible=[r for r in low if r['strict'] or r['reason']=='unresolved']
        witnesses=[(i,r) for i,r in enumerate(up) if r['strict']]
        clock=low[0]['clock_seconds']
        if not possible:
            if witnesses:raise ValueError('point witness excluded by interval')
            records.append(dict(path=p,excluded=True));continue
        lower=min(r['motion_lower'] if r['strict'] else 0. for r in possible)
        witness=min(witnesses,key=lambda x:x[1]['motion_cost']) if witnesses else None
        upper=witness[1]['motion_cost'] if witness else None
        if upper is not None and lower>upper+1e-7:raise ValueError('invalid scale bounds')
        r=dict(path=p,excluded=False,motion_lower=min(lower,upper) if upper is not None else lower,
            motion_cost=upper,clock_seconds=clock,witness_index=witness[0] if witness else None,
            possible_bins=len(possible),witness_bins=len(witnesses))
        records.append(r);available[p]=r
    partitions=[]
    for p in pc.covers(len(groups),available):
        q=[available[x] for x in p]
        upper=sum(x['motion_cost'] for x in q) if all(x['motion_cost'] is not None for x in q) else None
        partitions.append(dict(paths=p,links=len(groups)-len(p),motion_cost=upper,
            motion_lower=sum(x['motion_lower'] for x in q),clock_seconds=sum(x['clock_seconds'] for x in q)))
    target=item['target']
    target_possible=all(p in available for p in target)
    target_witness=target_possible and all(available[p]['motion_cost'] is not None for p in target)
    ranked=sorted((pc.cost(p,cal)-cal['reward']*p['links'],p['paths'])
                  for p in partitions if p['motion_cost'] is not None)
    score=dict(scored=False,reason='no_complete_witness')
    if ranked:
        value,p=ranked[0]
        other=[pc.cost(q,cal,lower=True)-cal['reward']*q['links'] for q in partitions if q['paths']!=p]
        margin=min(other)-value if other else None
        from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
        events=joint.transitions([[i for k in path for i in groups[k]] for path in p],rows,e['side'],dt)
        score=dict(scored=True,paths=p,exact_partition=p==target,objective=value,margin=margin,
                   **joint.score(events,e['truth'],e['credits']))
    return dict(score=score,target_possible=target_possible,target_witness=target_witness,
                paths=records,partitions=partitions)


def evaluate(item,radius,scale,cal,edges):
    lower=[];upper=[];counts=[]
    for lo,hi in zip(edges[:-1],edges[1:],strict=True):
        b=bound_matrix(item,radius,lo,hi)
        p=bound_matrix(item,radius,(lo+hi)/2)
        if p is None:raise ValueError('point scale outside qualified range')
        # Every point witness polygon must be contained in the interval
        # bound, after accounting for the common floor constraints.
        cap=(region.FLOOR@region.NORMALS.T).max(0)
        ids=list(item['samples'])
        if np.any(np.minimum(p[ids],cap)>b[ids]+1e-7):
            raise ValueError('point bound exceeds interval envelope')
        def fit(bounds):
            e=dict(item['e'],bounds=bounds.tolist())
            return solver.evaluate(model.prepare(e,item['pairs'],MODE),scale,False,bound_gap=GAP)
        l=fit(b);u=fit(p);lower.append(path_index(l));upper.append(path_index(u))
        counts.append(dict(lo=float(lo),hi=float(hi),midpoint=float((lo+hi)/2),
            lower_strict=sum(x['strict'] for x in l['paths']),lower_unresolved=l['unresolved_paths'],
            upper_strict=sum(x['strict'] for x in u['paths']),upper_unresolved=u['unresolved_paths'],
            iterations=sum(x.get('iterations',0) for x in l['paths']+u['paths'])))
    result=combine(item,lower,upper,cal)
    result['bins']=counts
    return result


def side_readout(item,scale,cal):
    """Isolate crossing readout from exact-side labels on selected paths.

    Keep original side constraints and run boundaries: this tests readout,
    not side-free association. Unknown rows are not treated as transitions.
    """
    from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
    e=item['e'];b=np.asarray(e['bounds']);states=[None]*len(e['rows'])
    definite=wrong=0
    for i in item['samples']:
        poly=region.region(b[i])
        state='inside' if poly[:,1].min()>0 else 'outside' if poly[:,1].max()<0 else None
        states[i]=state
        if state is not None:
            definite+=1;wrong+=state!=e['side'][i]
    prepared=model.prepare(e,item['pairs'],MODE)
    _,score,info=solver.settle_certified(prepared,scale,cal,False)
    if not score['scored']:raise ValueError('exact-height control unavailable')
    paths=[[i for k in path for i in e['groups'][k] if states[i] is not None] for path in score['paths']]
    events=joint.transitions(paths,e['rows'],states,e['dt'])
    return dict(control=score,readout=joint.score(events,e['truth'],e['credits']),
                definite=definite,wrong=wrong,rows=len(item['samples']),solver=info)


def load_items(f):
    files=f['bindings']['files']
    def load(k):return json.loads(Path(f[k]).read_bytes())
    acq=load('evidence_raw');prior=load('material_raw');material=load('material_map_raw')
    measured={tuple(c['key']):c for c in prior['scene_receipts']}
    workers={tuple(c['key']):c['worker_files'] for c in material['cases']}
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    train,_=ground.split(co)
    heights=[a['actor_height_m'] for s in train for a in json.loads(Path(specs[s.key]).read_bytes())['actors']]
    if [min(heights),max(heights)]!=f['height_range']:raise ValueError('training scale range differs')
    cases={tuple(c['key']):c for c in acq['cases']}
    radius=np.asarray(f['radius'])
    for s in co.scenes:
        if s.key not in cases:continue
        c=cases[s.key];p=c['evidence_path']
        if files[p]!=c['evidence_sha256']:raise ValueError('evidence differs')
        e=json.loads(Path(p).read_bytes());data=co.observations(s)
        rows=v.observation_index(data,s.source.fps);audit=co.audit(s,data)
        if e['rows']!=rows or e['credits']!=audit['credits'] or e['observation_binding']!=data['binding']:
            raise ValueError('source evidence differs')
        variants,_=v.variants(s,data,audit);spec=json.loads(Path(specs[s.key]).read_bytes())
        shape=tuple(data['shape']);cameras={r:relative.basis(a,shape) for r,a in spec['cameras'].items()}
        actor_height={a['actor_id']:a['actor_height_m'] for a in spec['actors']}
        coarse=region.bounds(data,rows,spec['cameras'])+f['expansion']
        w=c['worker_files']
        if any(files.get(k)!=h for k,h in w.items()):raise ValueError('worker differs')
        meta=Path(next(k for k in w if k.endswith('/result.json')))
        old=next(k for k in workers[s.key] if k.endswith('/result.json'))
        if files[old]!=workers[s.key][old]:raise ValueError('material census differs')
        hits=height.read_hits(meta.parent,json.loads(meta.read_bytes()),*variants['visible_exact'],
                              json.loads(Path(old).read_bytes()))
        samples={};rays={}
        for i in sorted(map(int,e['exact'])):
            r=rows[i];cal=cameras[r['camera_role']];owner=e['credits'][i][0]
            mask=unpack(data['masks'][i],shape).ravel()
            pixels,xyz=hits[r['camera_role'],r['frame_index'],owner]
            keep=mask[pixels];pixels=pixels[keep];xyz=xyz[keep]
            if len(pixels)<10 or len(pixels)<.2*mask.sum():raise ValueError('prior height support differs')
            z=xyz[:,2].astype(np.float64)/actor_height[owner]
            row=(pixels,z,shape,cal)
            b=point_support(row,actor_height[owner],radius,coarse[i])
            if not np.allclose(b,e['bounds'][i],rtol=0,atol=1e-7):
                raise ValueError('normalized exact-scale height replay differs')
            samples[i]=row;rays[i]=ray_data(pixels,z,shape,cal)
        m=measured[s.key]
        if files[m['path']]!=m['sha256']:raise ValueError('measurement differs')
        pairs=json.loads(Path(m['path']).read_bytes())['pairs']
        yield dict(e=e,coarse=coarse,samples=samples,rays=rays,pairs=pairs,
            target=pc.true_paths(e['groups'],rows,e['credits'],e['dt']))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    trained=json.loads(Path(f['calibration_raw']).read_bytes())
    if not trained['gate'] or trained['mode']!=MODE or trained['coupled']:raise ValueError('control differs')
    scale=trained['scale'];cal=trained['calibration'];radius=np.asarray(f['radius'])
    edges=np.linspace(*f['height_range'],BINS+1)
    out=Path(f['result_path']).parent;cases=[];cv2.setNumThreads(1)
    scale_open=True
    for item in load_items(f):
        key=item['e']['key'];checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest:raise ValueError('checkpoint differs')
        else:
            side=side_readout(item,scale,cal)
            result=evaluate(item,radius,scale,cal,edges) if scale_open else None
            c=dict(key=key,freeze_sha256=digest,side=side,result=result)
            publish(checkpoint,c)
        cases.append(c)
        if c['result'] is not None:
            s=c['result']['score']
            expected=dict(tp=0 if key[1]=='negative' else 2,fp=0,fn=0)
            scale_open=bool(s['scored'] and s['exact_partition']
                and (s['margin'] is None or s['margin']>pc.COST_TOL)
                and all(s[k]==expected for k in ('actor_interval125','midpoint500')))
        print(key,'side',c['side']['readout']['actor_interval125'],
              'scale',None if c['result'] is None else c['result']['score'],flush=True)
    if len(cases)!=6 or {c['key'][0] for c in cases}!={'continuation-00','continuation-02'}:
        raise ValueError('training scope differs')
    gate=scale_open and all(c['result'] is not None for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],edges=edges.tolist(),
        cases=cases,gate=gate,decision='shared_body_scale_capacity_qualified' if gate
        else 'shared_body_scale_capacity_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
