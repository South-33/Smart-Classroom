"""Capture training-only height regions and motion for whole-path diagnostics.

Use the already qualified pose replay and training envelope. Store compact
derived evidence, not decoded RGB, and retain the privileged supervision.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    ground_region_capacity as region, joint_episode_association as joint,
    observable_ground_state as ground, region_scaled_motion as scaled,
    relative_ground_motion as relative, surface_height_capacity as height,
    visible_geometry as v,
)
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file


def motion(scene,data,rows,groups,exact,b,cameras):
    shape=tuple(data['shape'])
    cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    ids=[i for g in groups for i in g]
    intervals={i:scaled.depth_interval(b[i],cal[rows[i]['camera_role']]) for i in ids}
    if any(x is None for x in intervals.values()):raise ValueError('empty depth region')
    depths={i:sum(x)/2 for i,x in intervals.items()}
    roots={i:relative.depth(exact[i],cal[rows[i]['camera_role']]) for i in ids}
    frames={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    masks={i:unpack(data['masks'][i],shape) for i in ids}
    pairs=sorted([(i,j) for g in groups for i,j in zip(g,g[1:])],
        key=lambda e:(rows[e[0]]['camera_role'],rows[e[0]]['frame_index'],rows[e[1]]['frame_index']))
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    last=None;result=[]
    for i,j in pairs:
        role=rows[i]['camera_role'];t,u=rows[i]['frame_index'],rows[j]['frame_index']
        a,c=masks[i],masks[j]
        if (role,t,u)!=last:
            aa,bb=[cv2.imread(str(scene.source.folder/frames[role,k]),cv2.IMREAD_GRAYSCALE) for k in (t,u)]
            if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:
                raise ValueError('source image differs')
            fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None);last=(role,t,u)
        f=relative.flow_pairs(a,c,fw,bw);g=relative.flow_pairs(c,a,bw,fw)
        result.append(dict(edge=[i,j],exact=(exact[j]-exact[i]).tolist(),
            flow_region_depth=relative.bidirectional(a,c,f,g,cal[role],depths[i],depths[j]),
            flow_depth=relative.bidirectional(a,c,f,g,cal[role],roots[i],roots[j])))
    return result,dict(rows=len(ids),covered=sum(intervals[i][0]<=roots[i]<=intervals[i][1] for i in ids))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    train,_=ground.split(co)
    scenes=[s for s in train if s.key[0].startswith('continuation')]
    if {s.key for s in scenes}!={(k,t) for k in ('continuation-00','continuation-02')
                                 for t in ('positive','negative','counterflow')}:
        raise ValueError('training scope differs')
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    material={tuple(c['key']):c for c in json.loads(Path(f['material_raw']).read_bytes())['cases']}
    radius=np.asarray(f['radius'])
    original=np.max([json.loads(Path(p).read_bytes())['radius'] for p in f['calibration_workers']],axis=0)
    if not np.array_equal(radius,original):raise ValueError('training radius differs')
    blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']:raise ValueError('Blender differs')
    output=Path(f['result_path']).parent;cv2.setNumThreads(1);cases=[]
    for s in scenes:
        folder=output/s.key[0]/s.key[1];folder.mkdir(parents=True,exist_ok=True)
        worker=folder/'surface';checkpoint=folder/'worker-checkpoint.json';cache=folder/'evidence.json'
        data=co.observations(s)
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest or c['source_sha256']!=s.source.source_sha256:
                raise ValueError('checkpoint differs')
            for p,h in c['files'].items():
                if sha256_file(Path(p))!=h:raise ValueError('worker differs')
        else:
            if worker.exists():raise FileExistsError('preserve incomplete worker: '+str(worker))
            with (folder/'blender.log').open('w',encoding='utf-8') as log:
                subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                    '--python',f['worker'],'--','--renderer',f['renderer'],'--proxy',f['proxy'],
                    '--base',f['base'],'--spec',specs[s.key],'--output',str(worker),'--mode','measure'],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            c=dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,
                   files={p.as_posix():sha256_file(p) for p in worker.iterdir() if p.is_file()})
            publish(checkpoint,c)
        if cache.exists():
            evidence=json.loads(cache.read_bytes())
            if evidence['freeze_sha256']!=digest or evidence['worker_files']!=c['files']:
                raise ValueError('cache differs')
        else:
            meta=json.loads((worker/'result.json').read_bytes())
            if (meta['spec_sha256']!=s.source.spec_sha256 or not meta['pose_replay']
                    or meta['mode']!='measure' or meta['edges']!=height.EDGES.tolist()):
                raise ValueError('pose provenance differs')
            audit=co.audit(s,data);credits=audit['credits'];variants,_=v.variants(s,data,audit)
            old=next(p for p in material[s.key]['worker_files'] if p.endswith('/result.json'))
            if files[old]!=material[s.key]['worker_files'][old]:raise ValueError('material census differs')
            hits=height.read_hits(worker,meta,*variants['visible_exact'],json.loads(Path(old).read_bytes()))
            spec=json.loads(Path(specs[s.key]).read_bytes())
            rows=v.observation_index(data,s.source.fps);dt=1000/s.source.fps
            y,admit=ground.targets(data,rows,credits,spec['actors']);ids=ground.exact_admission(rows,y,admit)
            exact,side=joint.state_measurements(rows,credits,spec['actors'],ids)
            groups=relative.runs(ids,rows,credits,side,dt)
            shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
            b=region.bounds(data,rows,spec['cameras'])+f['expansion'];supported=0
            for i in ids:
                r=rows[i];role=r['camera_role'];p,z=hits[role,r['frame_index'],credits[i][0]]
                mask=unpack(data['masks'][i],shape).ravel();keep=mask[p]
                if keep.sum()<10 or keep.sum()<.2*mask.sum():continue
                bound=height.height_support(p[keep],z[keep],shape,cal[role],radius,'height')
                if bound is not None:b[i]=bound;supported+=1
            pairs,depth=motion(s,data,rows,groups,exact,b,spec['cameras'])
            evidence=dict(freeze_sha256=digest,key=s.key,layout_sha256=s.layout_sha256,
                source_sha256=s.source.source_sha256,observation_binding=data['binding'],worker_files=c['files'],
                rows=rows,dt=dt,bounds=b.tolist(),side=side,groups=groups,credits=credits,
                exact={str(i):p.tolist() for i,p in exact.items()},truth=co.truth(s),pairs=pairs,
                census=dict(admitted=len(ids),supported=supported,runs=len(groups),pairs=len(pairs),
                    root_coverage=sum(int(np.all(exact[i]@region.NORMALS.T<=b[i]+1e-8)) for i in ids),
                    depth_coverage=depth['covered'],measured={m:sum(x[m] is not None for x in pairs)
                        for m in ('flow_region_depth','flow_depth')}))
            publish(cache,evidence)
        if tuple(evidence['key'])!=s.key or evidence['observation_binding']!=data['binding']:
            raise ValueError('cache source differs')
        case=dict(key=s.key,layout_sha256=s.layout_sha256,evidence_path=cache.as_posix(),
            evidence_sha256=sha256_file(cache),worker_files=c['files'],census=evidence['census'])
        cases.append(case)
        print(s.key,case['census'],flush=True)
    summary={k:sum(c['census'][k] for c in cases)
             for k in ('admitted','supported','runs','pairs','root_coverage','depth_coverage')}
    summary['measured']={m:sum(c['census']['measured'][m] for c in cases)
                         for m in ('flow_region_depth','flow_depth')}
    if summary['admitted']!=1267 or summary['runs']!=40:raise ValueError('training extent differs')
    gate=summary['supported']>=.95*summary['admitted'] and summary['root_coverage']>=.95*summary['admitted']
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,cases=cases,gate=gate,
        decision='training_continuity_evidence_qualified' if gate else 'training_continuity_evidence_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
