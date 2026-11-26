"""Freeze pooled training calibration before opening the dense external gate."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_row_motion as model, correlated_row_solver as solver,
    full_row_continuity as full, ground_region_capacity as region,
    path_continuity as pc, region_scaled_motion as scaled,
    relative_ground_motion as relative, state_evidence as tape,
    surface_height_capacity as height, velocity_support_capacity as velocity,
    visible_geometry as v,
)
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file


MODE='flow_region_depth'
COUPLED=False


def passes(score,kind):
    expected=dict(tp=0 if kind=='negative' else 2,fp=0,fn=0)
    return (score['scored'] and score['exact_partition']
            and (score['margin'] is None or score['margin']>pc.COST_TOL)
            and all(score[k]==expected for k in ('actor_interval125','midpoint500')))


def calibrate(f,digest):
    files=f['bindings']['files'];out=Path(f['result_path']).parent
    previous=json.loads(Path(f['training_comparison']).read_bytes())
    if not previous['summary'][MODE+'_observed_only']['gate']:raise ValueError('training gate not qualified')
    acq=json.loads(Path(f['evidence_raw']).read_bytes())
    material=json.loads(Path(f['material_raw']).read_bytes())
    measured={}
    for c in material['scene_receipts']:
        p=c['path']
        if files[p]!=c['sha256']:raise ValueError('measurement binding differs')
        measured[tuple(c['key'])]=json.loads(Path(p).read_bytes())['pairs']
    items=[]
    for c in acq['cases']:
        p=c['evidence_path']
        if files[p]!=c['evidence_sha256']:raise ValueError('evidence binding differs')
        e=json.loads(Path(p).read_bytes())
        if e['key']!=c['key'] or e['layout_sha256']!=c['layout_sha256']:raise ValueError('evidence differs')
        items.append(model.prepare(e,measured[tuple(c['key'])],MODE))
    if len(items)!=6 or {a['e']['key'][0] for a in items}!={'continuation-00','continuation-02'}:
        raise ValueError('training scope differs')
    scale=model.scales(items,COUPLED);cases=[]
    for a in items:
        checkpoint=out/('-'.join(a['e']['key'])+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['scale']!=scale:raise ValueError('checkpoint differs')
            c=velocity.canonicalize(saved['case'])
        else:
            c=solver.evaluate(a,scale,COUPLED);publish(checkpoint,dict(freeze_sha256=digest,scale=scale,case=c))
        cases.append(c)
        print(a['e']['key'],'target',c['target_supported'],'unresolved',c['unresolved_paths'],flush=True)
    cal=full.calibrate(cases,scale)
    scores=[dict(key=a['e']['key'],**pc.settle(c,cal,a['e'])) for a,c in zip(items,cases,strict=True)] if cal['valid'] else []
    gate=len(scores)==6 and all(passes(s,s['key'][1]) for s in scores)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        mode=MODE,coupled=COUPLED,scale=scale,calibration=cal,scores=scores,
        cases=cases,gate=gate,decision='correlated_pooled_calibration_qualified'
        if gate else 'correlated_pooled_calibration_reject'))


def reconstruct(f,digest,co,s,prior,workers,relative_prior,material,blender):
    files=f['bindings']['files'];out=Path(f['result_path']).parent
    folder=out/s.key[0]/s.key[1];folder.mkdir(parents=True,exist_ok=True)
    data=co.observations(s);audit=co.audit(s,data);variants,_=v.variants(s,data,audit)
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    if s.key in workers:
        bound=workers[s.key]
        if any(files.get(p)!=h for p,h in bound.items()):raise ValueError('worker binding differs')
        worker=Path(next(p for p in bound if p.endswith('/result.json'))).parent
    else:
        worker=folder/'surface';checkpoint=folder/'worker-checkpoint.json'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
                raise ValueError('worker checkpoint differs')
            bound=saved['files']
            for p,h in bound.items():
                if sha256_file(Path(p))!=h:raise ValueError('worker bytes differ')
        else:
            if worker.exists():raise FileExistsError('preserve incomplete worker: '+str(worker))
            with (folder/'blender.log').open('w',encoding='utf-8') as log:
                subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                    '--python',f['worker'],'--','--renderer',f['renderer'],'--proxy',f['proxy'],
                    '--base',f['base'],'--spec',specs[s.key],'--output',str(worker),'--mode','measure'],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            bound={p.as_posix():sha256_file(p) for p in worker.iterdir() if p.is_file()}
            publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,files=bound))
    meta=json.loads((worker/'result.json').read_bytes())
    if (meta['spec_sha256']!=s.source.spec_sha256 or not meta['pose_replay']
            or meta['mode']!='measure' or meta['edges']!=height.EDGES.tolist()):
        raise ValueError('surface provenance differs')
    old=next(p for p in material[s.key]['worker_files'] if p.endswith('/result.json'))
    if files[old]!=material[s.key]['worker_files'][old]:raise ValueError('material census differs')
    hits=height.read_hits(worker,meta,*variants['visible_exact'],json.loads(Path(old).read_bytes()))
    spec=json.loads(Path(specs[s.key]).read_bytes())
    obs,aud=[tape.read(Path(p),files[p]) for p in f['tapes']['/'.join(s.key)]]
    rows=v.observation_index(data,s.source.fps)
    if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:
        raise ValueError('tape differs')
    _,_,_,dt=tape.observation(obs)
    ids,exact,side,credits,truth,_,_=tape.supervision(obs,aud)
    groups=relative.runs(ids,rows,credits,side,dt)
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
    b=region.bounds(data,rows,spec['cameras'])+f['expansion'];radius=np.asarray(f['radius'])
    supported=0
    for i in ids:
        r=rows[i];role=r['camera_role'];p,z=hits[role,r['frame_index'],credits[i][0]]
        mask=unpack(data['masks'][i],shape).ravel();keep=mask[p]
        if keep.sum()<10 or keep.sum()<.2*mask.sum():continue
        value=height.height_support(p[keep],z[keep],shape,cal[role],radius,'height')
        if value is not None:b[i]=value;supported+=1
    if s.key in prior:
        measurement=prior[s.key]['measurement']
        depths={x['row']:x['interval'] for x in measurement['depths']}
        current={i:list(scaled.depth_interval(b[i],cal[rows[i]['camera_role']])) for i in ids}
        if current!=depths:raise ValueError('reconstructed depth regions differ')
    else:
        measurement=scaled.measure(s,data,obs,aud,b,spec['cameras'],relative_prior[s.key])
    pairs=[dict(edge=x['edge'],exact=x['truth'],values={MODE:x['values'][MODE]}) for x in measurement['pairs']]
    expected={(i,j) for g in groups for i,j in zip(g,g[1:])}
    if {tuple(x['edge']) for x in pairs}!=expected:raise ValueError('pair extent differs')
    for p in pairs:
        i,j=p['edge']
        if not np.array_equal(p['exact'],exact[j]-exact[i]):raise ValueError('exact displacement differs')
    e=dict(key=s.key,rows=rows,dt=dt,bounds=b.tolist(),side=side,groups=groups,credits=credits,
           exact={str(i):p.tolist() for i,p in exact.items()},truth=truth)
    return e,pairs,dict(worker_files=bound,admitted=len(ids),supported=supported,runs=len(groups),
        pairs=len(pairs),measured=sum(x['values'][MODE] is not None for x in pairs),
        reused_measurement=s.key in prior,source_sha256=s.source.source_sha256,
        observation_binding=data['binding'])


def evaluate(f,digest):
    files=f['bindings']['files']
    def load(k):return json.loads(Path(f[k]).read_bytes())
    trained=load('calibration_raw')
    if not trained['gate'] or trained['mode']!=MODE or trained['coupled']!=COUPLED:
        raise ValueError('training calibration differs')
    scale=trained['scale'];cal=trained['calibration']
    hp=load('height_raw');radius=np.asarray(hp['radius'])
    if not np.array_equal(radius,f['radius']) or load('region_raw')['expansion']!=f['expansion']:
        raise ValueError('geometry calibration differs')
    prior={tuple(c['key']):c for c in load('dense_raw')['cases']}
    workers={tuple(c['key']):c['worker_files'] for c in hp['cases']}
    workers.update({k:c['worker_files'] for k,c in prior.items() if 'worker_files' in c})
    relative_prior={tuple(c['key']):c for c in load('relative_raw')['cases']}
    material={tuple(c['key']):c for c in load('material_raw')['cases']}
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    scenes=[s for s in co.scenes if s.key in relative_prior]
    if len(scenes)!=6 or {s.key[0] for s in scenes}!={'continuation-01','continuation-03'}:
        raise ValueError('external scope differs')
    if len(prior)!=5 or set(prior)!=set(workers):raise ValueError('prior extent differs')
    blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']:raise ValueError('Blender differs')
    cv2.setNumThreads(1);out=Path(f['result_path']).parent;cases=[]
    # Counterflow first, then both negatives and positives. Prior scores do
    # not choose parameters; stop on first strict gate failure.
    scenes.sort(key=lambda s:({'counterflow':0,'negative':1,'positive':2}[s.key[1]],s.key[0]))
    for s in scenes:
        folder=out/s.key[0]/s.key[1];folder.mkdir(parents=True,exist_ok=True)
        checkpoint=folder/'case.json'
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest or c['census']['source_sha256']!=s.source.source_sha256:
                raise ValueError('checkpoint differs')
            for p,h in c['census']['worker_files'].items():
                if sha256_file(Path(p))!=h:raise ValueError('worker differs')
        else:
            e,pairs,census=reconstruct(f,digest,co,s,prior,workers,relative_prior,material,blender)
            item=model.prepare(e,pairs,MODE)
            result=solver.evaluate(item,scale,COUPLED)
            score=pc.settle(result,cal,e)
            c=dict(freeze_sha256=digest,key=s.key,census=census,result=result,score=score)
            publish(checkpoint,c)
        cases.append(dict(key=s.key,census=c['census'],score=c['score'],
            target_supported=c['result']['target_supported'],unresolved=c['result']['unresolved_paths'],
            paths=len(c['result']['paths']),checkpoint=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        print(s.key,c['score'],flush=True)
        if not passes(c['score'],s.key[1]):break
    scored=[c['score'] for c in cases if c['score']['scored']]
    scores={k:{n:sum(s[k][n] for s in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    gate=len(cases)==6 and all(passes(c['score'],c['key'][1]) for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        mode=MODE,coupled=COUPLED,scale=scale,calibration=cal,cases=cases,scores=scores,
        not_run=[s.key for s in scenes[len(cases):]],gate=gate,
        decision='correlated_external_dense_qualified' if gate else 'correlated_external_dense_reject'))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    if f['phase']=='calibrate':calibrate(f,digest)
    elif f['phase']=='evaluate':evaluate(f,digest)
    else:raise ValueError('unknown phase')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
