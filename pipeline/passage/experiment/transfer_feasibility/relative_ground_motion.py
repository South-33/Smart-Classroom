"""Metric displacement from common visible pixels, not point differencing.

Privileged admission, same-owner pairs, depth and run anchors distinguish
measurement capacity from association. Neither the optical flow nor the
projective translation fit receives an actor ID or trajectory.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import observable_ground_state as ground
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.experiment.transfer_feasibility.material_map_capacity import read_maps
from pipeline.passage.training.source_binding import sha256_file


MODES=('point','material_depth','flow_depth','material_estimated_depth','flow_estimated_depth')


def basis(camera,shape):
    h,w=shape
    f=np.asarray(camera['forward'],np.float64);f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r)
    u=np.cross(r,f)
    focal=w/(2*np.tan(np.deg2rad(camera['hfov_deg'])/2))
    return np.asarray(camera['origin']),f,r,u,np.array([w/2,h/2]),focal


def depth(p,b):
    return float((np.r_[p,1.]-b[0])@b[1])


def translation(src,dst,b,scale):
    """Robust shared horizontal translation at a common source depth.

    All pixels share a nominal depth, not their actual surface depth; limb
    deformation and depth variation are intentionally not privileged.
    Fit the exact perspective equations with three Huber reweighting steps.
    """
    if len(src)<10 or not np.isfinite(scale) or scale<=0:return None
    _,f,r,u,center,focal=b
    a=(src-center)/focal;z=(dst-center)/focal
    a[:,1]*=-1;z[:,1]*=-1
    mat=np.stack([r[:2]-z[:,0,None]*f[:2],u[:2]-z[:,1,None]*f[:2]],axis=1)
    target=(z-a)*scale
    weight=np.ones(len(src))
    for _ in range(4):
        aw=mat*np.sqrt(weight[:,None,None]);yw=target*np.sqrt(weight[:,None])
        m=aw.reshape(-1,2);y=yw.ravel()
        sol,_,rank,s=np.linalg.lstsq(m,y,rcond=None)
        if rank!=2 or not np.isfinite(sol).all():return None
        error=np.linalg.norm(mat@sol-target,axis=1)
        # A pixel is a resolution floor, not a held-data tuned threshold.
        delta=max(scale/focal,1.4826*np.median(error))
        weight=np.minimum(1,delta/np.maximum(error,1e-12))
    return sol,float(s[0]/s[-1])


def material_pairs(a,b,m,shape):
    h,w=shape
    mm=m[m[:,2]==1];mm=mm[a.ravel()[mm[:,0]]&b.ravel()[mm[:,1]]]
    xy=lambda k:np.column_stack((k%w,k//w)).astype(np.float64)+.5
    return xy(mm[:,0]),xy(mm[:,1])


def flow_pairs(a,b,fw,bw):
    y,x=np.nonzero(a);h,w=a.shape
    p=np.column_stack((x,y)).astype(np.float32)
    d=fw[y,x];q=p+d
    valid=(q[:,0]>=0)&(q[:,0]<=w-1)&(q[:,1]>=0)&(q[:,1]<=h-1)
    rev=np.empty_like(d)
    for start in range(0,len(p),16000):
        sl=slice(start,start+16000)
        rev[sl]=cv2.remap(bw,q[sl,0][None,:],q[sl,1][None,:],cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)[0]
    valid&=np.linalg.norm(d+rev,axis=1)<=1.5+.05*np.linalg.norm(d,axis=1)
    ix=np.flatnonzero(valid);qq=np.rint(q[ix]).astype(np.intp)
    ix=ix[b[qq[:,1],qq[:,0]]]
    return p[ix].astype(np.float64)+.5,q[ix].astype(np.float64)+.5


def bidirectional(a,b,forward,backward,cal,da,db):
    counts=(len(forward[0]),len(backward[0]))
    if any(n<10 or n<.2*total for n,total in zip(counts,(a.sum(),b.sum()),strict=True)):
        return None
    x=translation(*forward,cal,da);y=translation(*backward,cal,db)
    if x is None or y is None:return None
    return dict(delta=((x[0]-y[0])/2).tolist(),condition=max(x[1],y[1]),
                cycle_m=float(np.linalg.norm(x[0]+y[0])),support=list(counts))


def runs(ids,rows,credits,side,dt):
    by=defaultdict(list)
    for i in ids:by[credits[i][0]].append(i)
    result=[]
    for g in by.values():
        g.sort(key=lambda i:rows[i]['frame_index'])
        r=[]
        for i in g:
            if r and (rows[i]['camera_role']!=rows[r[-1]]['camera_role'] or
                      side[i]!=side[r[-1]] or (rows[i]['frame_index']-rows[r[-1]]['frame_index'])*dt>125):
                result.append(r);r=[]
            r.append(i)
        if r:result.append(r)
    return result


def integrated(groups,exact,pred,measured,anchor):
    """Integrate every run without silently resetting a missing measurement."""
    out={};fallback=0
    for g in groups:
        out[g[0]]=np.asarray(exact[g[0]] if anchor=='exact' else pred[g[0]]).copy()
        for i,j in zip(g,g[1:]):
            delta=measured.get((i,j))
            if delta is None:
                delta=pred[j]-pred[i];fallback+=1
            out[j]=out[i]+delta
    return out,fallback


def audit(scene,data,credits,actors,cameras,truth,pred,maps):
    dt=1000/scene.source.fps;rows=v.observation_index(data,scene.source.fps)
    y,admit=ground.targets(data,rows,credits,actors)
    ids=ground.exact_admission(rows,y,admit);exact,side=joint.state_measurements(rows,credits,actors,ids)
    groups=runs(ids,rows,credits,side,dt)
    shape=tuple(data['shape']);cal={r:basis(c,shape) for r,c in cameras.items()}
    masks={i:unpack(data['masks'][i],shape) for i in ids}
    frame={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # Process chronological pairs, with a bounded cache of the last frame pair.
    pairs=sorted([(i,j) for g in groups for i,j in zip(g,g[1:])],
                 key=lambda e:(rows[e[0]]['camera_role'],rows[e[0]]['frame_index'],rows[e[1]]['frame_index']))
    measured={m:{} for m in MODES};details=[];last=None
    for i,j in pairs:
        r=rows[i]['camera_role'];t,u=rows[i]['frame_index'],rows[j]['frame_index'];a,b=masks[i],masks[j]
        if (r,t,u)!=last:
            aa,bb=[cv2.imread(str(scene.source.folder/frame[r,k]),cv2.IMREAD_GRAYSCALE) for k in (t,u)]
            if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:raise ValueError('source image differs')
            fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None);last=(r,t,u)
        mat=(material_pairs(a,b,maps[r][t,u],shape),material_pairs(b,a,maps[r][u,t],shape))
        flow=(flow_pairs(a,b,fw,bw),flow_pairs(b,a,bw,fw))
        d=exact[j]-exact[i];gap=(u-t)*dt
        values={'point':dict(delta=(pred[j]-pred[i]).tolist())}
        for name,(f,g) in [('material',mat),('flow',flow)]:
            for label,pos in [('depth',exact),('estimated_depth',pred)]:
                values[name+'_'+label]=bidirectional(a,b,f,g,cal[r],depth(pos[i],cal[r]),depth(pos[j],cal[r]))
        for name,x in values.items():
            if x is not None:measured[name][i,j]=np.asarray(x['delta'])
        details.append(dict(edge=[i,j],gap_ms=gap,truth=d.tolist(),legal=bool(np.linalg.norm(d)<=joint.SPEED*gap/1000+1e-8),values=values))
    arms={}
    # Recreate exact control using identical resources and settlement.
    arms['exact']=ground.settle(ids,rows,exact,side,credits,truth,dt)
    arms['point_raw']=ground.settle(ids,rows,dict(enumerate(pred)),side,credits,truth,dt)
    for mode in MODES:
        for anchor in ('exact','point'):
            p,missing=integrated(groups,exact,pred,measured[mode],anchor)
            a=ground.settle(ids,rows,p,side,credits,truth,dt)
            a['fallback_pairs']=missing
            errors=np.stack([p[i]-exact[i] for i in ids])
            a['position_p90_m']=float(np.quantile(np.linalg.norm(errors,axis=1),.9))
            arms[mode+'_'+anchor]=a
    return dict(key=scene.key,frames=len(data['rows']),pairs=details,runs=len(groups),arms=arms)


def summarize(cases):
    pairs=[x for c in cases for x in c['pairs'] if x['legal']]
    summary={}
    for mode in MODES:
        good=[x for x in pairs if x['values'][mode] is not None]
        errors=[np.linalg.norm(np.asarray(x['values'][mode]['delta'])-x['truth']) for x in good]
        rejected=sum(np.linalg.norm(x['values'][mode]['delta'])>joint.SPEED*x['gap_ms']/1000+1e-8 for x in good)
        summary[mode]=dict(pairs=len(pairs),measured=len(good),speed_rejected=int(rejected),
            supported_legal=len(good)-int(rejected),median_m=float(np.median(errors)) if errors else None,
            p90_m=float(np.quantile(errors,.9)) if errors else None)
    arms={}
    for name in cases[0]['arms']:
        a=[c['arms'][name] for c in cases]
        arms[name]={k:{m:sum(x[k][m] for x in a) for m in ('tp','fp','fn')} for k in ('midpoint500','actor_interval125')}
        arms[name]['fragments']=sum(x['fragments'] for x in a)
        arms[name]['negative_fp']=sum(c['arms'][name]['actor_interval125']['fp'] for c in cases if c['key'][1]=='negative')
        arms[name]['counterflow']={k:sum(c['arms'][name]['actor_interval125'][k] for c in cases if c['key'][1]=='counterflow') for k in ('tp','fp','fn')}
    return summary,arms


def run(path):
    f=json.loads(path.read_bytes())
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    _,held=ground.split(cohort);scenes=[s for s in held if s.key[0].startswith('continuation')]
    previous=json.loads(Path(f['ground_raw']).read_bytes());prior={tuple(c['key']):c for c in previous['cases']}
    material={tuple(c['key']):c for c in json.loads(Path(f['material_raw']).read_bytes())['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    torch.set_num_threads(2);cv2.setNumThreads(1)
    saved=torch.load(f['model'],map_location='cpu',weights_only=False)
    model=ground.Model(len(saved['mean']));model.load_state_dict(saved['model']);model.eval()
    fitted=(model,saved['mean'],saved['std'],saved['loss'])
    cases=[]
    for s in scenes:
        data=cohort.observations(s);rows=v.observation_index(data,s.source.fps)
        spec=json.loads(Path(specs[s.key]).read_bytes());credit=cohort.audit(s,data)['credits']
        features=ground.describe(data,rows,spec['cameras']);pred,selected=ground.infer(fitted,features)
        y,admit=ground.targets(data,rows,credit,spec['actors'])
        if ground.measurement(pred,y,admit,selected)!=prior[s.key]['metrics']['single']:raise ValueError('frozen prediction differs')
        files=material[s.key]['worker_files'];maps={}
        for role in ('inside','outside'):
            mp=next(p for p in files if p.endswith('/'+role+'.npz'))
            if f['bindings']['files'].get(mp)!=files[mp]:raise ValueError('material binding differs')
            n=sum(r['role']==role for r in data['rows'])
            maps[role]=read_maps(Path(mp),n,int(np.prod(data['shape'])))
        c=audit(s,data,credit,spec['actors'],spec['cameras'],cohort.truth(s),pred,maps)
        for a,b in [('exact','exact'),('point_raw','single_exact_side')]:
            if json.loads(json.dumps(c['arms'][a]))!=prior[s.key]['arms'][b]:raise ValueError('settlement parity differs')
        cases.append(c)
        print(s.key,{k:a['actor_interval125'] for k,a in c['arms'].items()},flush=True)
    if len(cases)!=6:raise ValueError('scope differs')
    summary,arms=summarize(cases)
    if summary['point']['pairs']!=1143 or summary['point']['speed_rejected']!=471:raise ValueError('link census differs')
    gates={}
    for mode in MODES[1:]:
        for anchor in ('exact','point'):
            name=mode+'_'+anchor;m=summary[mode];a=arms[name]
            gates[name]=dict(short_support=m['supported_legal']>=.95*m['pairs'],
                truth=a['actor_interval125']['tp']==a['midpoint500']['tp']==8,
                excess=a['actor_interval125']['fp']<=1 and a['midpoint500']['fp']<=1,
                negative=a['negative_fp']==0,counterflow=a['counterflow']==dict(tp=4,fp=0,fn=0))
    passing=[k for k,g in gates.items() if all(g.values())]
    publish(Path(f['result_path']),dict(freeze_sha256=sha256_file(path),bindings=f['bindings'],
        summary=summary,arms=arms,gates=gates,passing=passing,cases=cases,decision='metric_motion_qualified' if passing else 'metric_motion_reject'))
    print(json.dumps(dict(summary=summary,arms=arms,gates=gates,passing=passing),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
