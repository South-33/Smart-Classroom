"""Privileged metric surface-height capacity on the decisive positive scenes."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import ground_region_capacity as region
from pipeline.passage.experiment.transfer_feasibility import observable_ground_state as ground
from pipeline.passage.experiment.transfer_feasibility import relative_ground_motion as relative
from pipeline.passage.experiment.transfer_feasibility import state_evidence as tape
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file


EDGES=np.arange(-.25,2.5,.25)
MODES=('band','height','surface')


def height_support(pixels,xyz,shape,cal,radius,mode):
    """Known height bounds and conservative train-only horizontal offset.

    Exact-height arm retains a fixed 1mm height interval for projection
    precision, including the ill-conditioned near-horizontal rays.
    """
    if mode not in MODES or not len(xyz):raise ValueError('invalid height measurement')
    z=xyz[:,2].astype(np.float64)
    band=np.clip(np.searchsorted(EDGES,z,side='right')-1,0,len(radius)-1)
    if np.any(z<EDGES[0]) or np.any(z>EDGES[-1]):raise ValueError('height outside fixed range')
    if mode=='surface':
        upper=xyz[:,:2]@region.NORMALS.T
    else:
        _,w=shape;origin,f,r,u,c,k=cal
        xy=np.column_stack((pixels%w,pixels//w)).astype(np.float64)+.5
        q=(xy-c)/k;rays=f+q[:,0,None]*r-q[:,1,None]*u
        dz=rays[:,2];flat=np.abs(dz)<1e-12;safe=np.where(flat,1.,dz)
        lo,hi=(EDGES[band],EDGES[band+1]) if mode=='band' else (z-.001,z+.001)
        a=(lo-origin[2])/safe;b=(hi-origin[2])/safe
        low=np.maximum(0,np.minimum(a,b));high=np.minimum(region.RANGE,np.maximum(a,b))
        low[flat]=0;high[flat]=np.where((lo[flat]<=origin[2])&(hi[flat]>=origin[2]),region.RANGE,-1)
        good=high>=low
        if not good.any():return None
        x=origin[:2]+low[good,None]*rays[good,:2]
        y=origin[:2]+high[good,None]*rays[good,:2]
        upper=np.maximum(x@region.NORMALS.T,y@region.NORMALS.T)
        band=band[good]
    return np.quantile(upper+radius[band,None],region.PIXEL_QUANTILE,axis=0)


def read_hits(worker,meta,exact_data,exact_credit,previous):
    """Verify every stored visible pixel and previous qualified ray census."""
    if meta['frames']!=previous['frames'] or meta['topology']!=previous['topology']:
        raise ValueError('prior material ray census differs')
    shape=tuple(meta['shape']);rows=v.observation_index(exact_data,16)
    expected={(r['camera_role'],r['frame_index'],exact_credit[r['index']][0]):
              np.flatnonzero(unpack(exact_data['masks'][r['index']],shape)) for r in rows}
    result={}
    for role,frames in meta['frames'].items():
        with np.load(worker/(role+'.npz'),allow_pickle=False) as f:
            keys,offsets,pixels,xyz=(f[k] for k in ('keys','offsets','pixels','xyz'))
        pairs=[(t,a) for t in range(len(frames)) for a in range(len(meta['actors']))]
        if (keys.tolist()!=[list(p) for p in pairs] or offsets.shape!=(len(keys)+1,) or
                offsets[0]!=0 or offsets[-1]!=len(pixels) or np.any(np.diff(offsets)<0) or
                xyz.shape!=(len(pixels),3) or pixels.dtype!=np.int32 or
                not np.all(np.isfinite(xyz).all(1)|np.isnan(xyz).all(1))):
            raise ValueError('surface export extent differs')
        for (tick,a),lo,hi in zip(pairs,offsets[:-1],offsets[1:],strict=True):
            key=role,tick,meta['actors'][a];p=pixels[lo:hi];z=xyz[lo:hi]
            if not np.array_equal(p,expected.get(key,np.empty(0,np.int32))):
                raise ValueError('surface pixel extent differs')
            c=frames[tick]['actors'][key[2]]
            good=np.isfinite(z).all(1)
            if int(good.sum())!=c['ray_hits']:raise ValueError('surface hit count differs')
            result[key]=(p[good],z[good])
    return result


def evaluate(data,obs,aud,spec,hits,radius,coarse,prior):
    rows,_,_,_=tape.observation(obs)
    ids,_,_,credits,_,_,_=tape.supervision(obs,aud)
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
    values={m:coarse.copy() for m in MODES}
    support={m:0 for m in MODES};counts=[]
    for i in ids:
        r=rows[i];role=r['camera_role'];key=role,r['frame_index'],credits[i][0]
        mask=unpack(data['masks'][i],shape).ravel()
        p,z=hits[key];inside=mask[p];p=p[inside];z=z[inside]
        counts.append(dict(row=i,hits=len(p),pixels=int(mask.sum())))
        if len(p)<10 or len(p)<.2*mask.sum():continue
        for m in MODES:
            b=height_support(p,z,shape,cal[role],radius,m)
            if b is not None:values[m][i]=b;support[m]+=1
    return dict(support=support,pixel_counts=counts,
                arms={m:region.evaluate(obs,aud,values[m],prior) for m in MODES})


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=h for k,h in cohort.data_bindings().items()):raise ValueError('cohort differs')
    train,held=ground.split(cohort)
    training=[s for s in train if s.key[1]=='positive']
    testing=[s for s in held if s.key[0].startswith('continuation') and s.key[1]=='positive']
    if len(training)!=6 or len(testing)!=2:raise ValueError('scope differs')
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    relative_prior={tuple(c['key']):c for c in json.loads(Path(f['relative_raw']).read_bytes())['cases']}
    region_prior=json.loads(Path(f['region_raw']).read_bytes())
    baseline={tuple(c['key']):c for c in region_prior['cases']}
    material={tuple(c['key']):c for c in json.loads(Path(f['material_raw']).read_bytes())['cases']}
    blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']:raise ValueError('Blender path differs')
    output=Path(f['result_path']).parent;cv2.setNumThreads(1)
    def replay(s,mode):
        folder=output/mode/s.key[0]/s.key[1];checkpoint=folder/'worker-checkpoint.json'
        worker=folder/'surface'
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest or c['source_sha256']!=s.source.source_sha256:raise ValueError('checkpoint differs')
            for p,h in c['files'].items():
                if sha256_file(Path(p))!=h:raise ValueError('worker file differs')
        else:
            folder.mkdir(parents=True,exist_ok=True)
            if worker.exists():raise FileExistsError('preserve incomplete worker: '+str(worker))
            with (folder/'blender.log').open('w',encoding='utf-8') as log:
                completed=subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                    '--python',f['worker'],'--','--renderer',f['renderer'],'--proxy',f['proxy'],'--base',f['base'],
                    '--spec',specs[s.key],'--output',str(worker),'--mode',mode],stdout=log,stderr=subprocess.STDOUT,check=False)
            if completed.returncode:raise RuntimeError('height worker failed: '+str(folder/'blender.log'))
            c=dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,
                   files={p.as_posix():sha256_file(p) for p in worker.iterdir() if p.is_file()})
            publish(checkpoint,c)
        m=json.loads((worker/'result.json').read_bytes())
        if m['spec_sha256']!=s.source.spec_sha256 or not m['pose_replay'] or m['mode']!=mode or m['edges']!=EDGES.tolist():
            raise ValueError('height replay provenance differs')
        return worker,m,c['files']
    radius=np.zeros(len(EDGES)-1);train_cases=[]
    for s in training:
        # Verify original native source before replaying its geometry.
        cohort.observations(s)
        _,m,files=replay(s,'calibrate')
        rr=np.asarray(m['radius']);radius=np.maximum(radius,rr)
        train_cases.append(dict(key=s.key,poses=m['poses'],radius=rr.tolist(),worker_files=files))
        print(s.key,'training radius',float(rr.max()),flush=True)
    print('frozen train-only envelope',radius.tolist(),flush=True)
    cases=[]
    for s in testing:
        data=cohort.observations(s);credits=cohort.audit(s,data);variants,_=v.variants(s,data,credits)
        spec=json.loads(Path(specs[s.key]).read_bytes())
        worker,m,files=replay(s,'measure')
        old=material[s.key]['worker_files'];mp=next(p for p in old if p.endswith('/result.json'))
        if f['bindings']['files'][mp]!=old[mp]:raise ValueError('prior material binding differs')
        d,cr=variants['visible_exact'];hits=read_hits(worker,m,d,cr,json.loads(Path(mp).read_bytes()))
        obs,aud=[tape.read(Path(p),f['bindings']['files'][p]) for p in f['tapes']['/'.join(s.key)]]
        rows=v.observation_index(data,s.source.fps)
        if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:raise ValueError('tape differs')
        coarse=region.bounds(data,rows,spec['cameras'])+region_prior['expansion']
        a=region.evaluate(obs,aud,coarse,relative_prior[s.key])
        if json.loads(json.dumps(a))!={k:x for k,x in baseline[s.key].items() if k!='key'}:
            raise ValueError('coarse region replay differs')
        c=dict(key=s.key,worker_files=files,**evaluate(data,obs,aud,spec,hits,radius,coarse,relative_prior[s.key]))
        cases.append(c)
        print(s.key,'support',c['support'],{m:{k:x['actor_interval125'] for k,x in a['arms']['exact_relative'].items()
              if k in ('center','joint')} for m,a in c['arms'].items()},flush=True)
    summary={};gates={}
    for m in MODES:
        xs=[c['arms'][m] for c in cases]
        s={k:sum(x[k] for x in xs) for k in ('admitted','row_cover','side_definite','side_correct')}
        s['supported']=sum(c['support'][m] for c in cases)
        s['median_row_area']=float(np.median([p for x in xs for p in x['row_areas']]))
        for mode in ('exact_relative','flow_estimated_depth'):
            a=[x['arms'][mode] for x in xs]
            r={k:sum(x[k] for x in a) for k in ('runs','strict','infeasible','true_anchor_covered')}
            for label in ('center','joint'):
                if all(label in x for x in a):
                    r[label]={k:{n:sum(x[label][k][n] for x in a) for n in ('tp','fp','fn')}
                              for k in ('actor_interval125','midpoint500')}
                    gates[m+'_'+mode+'_'+label]=dict(support=s['supported']>=.95*s['admitted'],
                        coverage=s['row_cover']>=.95*s['admitted'],strict=r['strict']==r['runs'],
                        truth=r[label]['actor_interval125']==r[label]['midpoint500']==dict(tp=4,fp=0,fn=0))
            s[mode]=r
        summary[m]=s
    passing=[k for k,g in gates.items() if all(g.values())]
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],radius=radius.tolist(),
        training=train_cases,cases=cases,summary=summary,gate=gates,passing=passing,
        decision='height_preflight_complete'))
    print(json.dumps(dict(summary=summary,passing=passing),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
