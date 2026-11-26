"""Use the same absolute height regions to establish metric flow scale.

Two privileged positive-scene controls, no new fitting or held calibration.
The nominal depth is the midpoint of the entire feasible depth interval,
not the root position of a selected anchor or an exact side label.
"""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import coherent_region_motion as coherent
from pipeline.passage.experiment.transfer_feasibility import ground_region_capacity as region
from pipeline.passage.experiment.transfer_feasibility import relative_ground_motion as relative
from pipeline.passage.experiment.transfer_feasibility import state_evidence as tape
from pipeline.passage.experiment.transfer_feasibility import surface_height_capacity as height
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


def depth_interval(bounds,cal):
    poly=region.region(bounds)
    if not len(poly):return None
    d=[relative.depth(p,cal) for p in poly]
    return float(min(d)),float(max(d))


def measure(scene,data,obs,aud,b,cameras,prior):
    rows,pred,_,dt=tape.observation(obs)
    ids,exact,side,credits,_,_,_=tape.supervision(obs,aud)
    groups=relative.runs(ids,rows,credits,side,dt)
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    depths={i:depth_interval(b[i],cal[rows[i]['camera_role']]) for i in ids}
    if any(x is None for x in depths.values()):raise ValueError('empty height region')
    depth={i:sum(x)/2 for i,x in depths.items()}
    root={i:relative.depth(exact[i],cal[rows[i]['camera_role']]) for i in ids}
    mask={i:unpack(data['masks'][i],shape) for i in ids}
    frames={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    pairs=sorted([(i,j) for g in groups for i,j in zip(g,g[1:])],
        key=lambda e:(rows[e[0]]['camera_role'],rows[e[0]]['frame_index'],rows[e[1]]['frame_index']))
    old={tuple(x['edge']):x for x in prior['pairs']}
    if set(old)!=set(pairs):raise ValueError('pair extent differs')
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    last=None;details=[]
    for i,j in pairs:
        r=rows[i]['camera_role'];t,u=rows[i]['frame_index'],rows[j]['frame_index']
        a,c=mask[i],mask[j]
        if (r,t,u)!=last:
            aa,bb=[cv2.imread(str(scene.source.folder/frames[r,k]),cv2.IMREAD_GRAYSCALE) for k in (t,u)]
            if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:raise ValueError('source image differs')
            fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None);last=(r,t,u)
        f=relative.flow_pairs(a,c,fw,bw);g=relative.flow_pairs(c,a,bw,fw)
        values={}
        for label,da,db in (
            ('flow_depth',root[i],root[j]),
            ('flow_estimated_depth',relative.depth(pred[i],cal[r]),relative.depth(pred[j],cal[r])),
            ('flow_region_depth',depth[i],depth[j])):
            values[label]=relative.bidirectional(a,c,f,g,cal[r],da,db)
        for k in ('flow_depth','flow_estimated_depth'):
            if values[k]!=old[i,j]['values'][k]:raise ValueError('flow replay differs: '+k)
        details.append(dict(edge=[i,j],truth=old[i,j]['truth'],values=values))
    return dict(depths=[dict(row=i,interval=depths[i],region=depth[i],exact=root[i],
        estimated=relative.depth(pred[i],cal[rows[i]['camera_role']])) for i in ids],pairs=details)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    co=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    hp=json.loads(Path(f['height_raw']).read_bytes());radius=np.asarray(hp['radius'])
    prior={tuple(c['key']):c for c in hp['cases']}
    motion={tuple(c['key']):c for c in json.loads(Path(f['relative_raw']).read_bytes())['cases']}
    solved={tuple(c['key']):c['arms'] for c in json.loads(Path(f['coherent_raw']).read_bytes())['cases']}
    material={tuple(c['key']):c for c in json.loads(Path(f['material_raw']).read_bytes())['cases']}
    expansion=json.loads(Path(f['region_raw']).read_bytes())['expansion']
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    cv2.setNumThreads(1);cases=[]
    for s in co.scenes:
        if s.key not in prior:continue
        data=co.observations(s);credit=co.audit(s,data);variants,_=v.variants(s,data,credit)
        spec=json.loads(Path(specs[s.key]).read_bytes());rows=v.observation_index(data,s.source.fps)
        obs,aud=[tape.read(Path(p),f['bindings']['files'][p]) for p in f['tapes']['/'.join(s.key)]]
        if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:raise ValueError('tape differs')
        ids,_,_,credits,_,_,_=tape.supervision(obs,aud)
        worker=Path(next(p for p in prior[s.key]['worker_files'] if p.endswith('/result.json'))).parent
        meta=json.loads((worker/'result.json').read_bytes())
        old=Path(next(p for p in material[s.key]['worker_files'] if p.endswith('/result.json')))
        hits=height.read_hits(worker,meta,*variants['visible_exact'],json.loads(old.read_bytes()))
        shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
        b=region.bounds(data,rows,spec['cameras'])+expansion
        for i in ids:
            r=rows[i];role=r['camera_role'];p,z=hits[role,r['frame_index'],credits[i][0]]
            keep=unpack(data['masks'][i],shape).ravel()[p]
            b[i]=height.height_support(p[keep],z[keep],shape,cal[role],radius,'height')
        base=region.evaluate(obs,aud,b,motion[s.key])
        if json.loads(json.dumps(base))!=prior[s.key]['arms']['height']:raise ValueError('height replay differs')
        measurement=measure(s,data,obs,aud,b,spec['cameras'],motion[s.key])
        # Reuse the frozen three-arm solver verbatim. Replace only the
        # estimated-depth flow slot with the new measured scale and label
        # its output explicitly; the two unchanged arms must replay exactly.
        substitute=copy.deepcopy(motion[s.key])
        m={tuple(x['edge']):x['values']['flow_region_depth'] for x in measurement['pairs']}
        for x in substitute['pairs']:x['values']['flow_estimated_depth']=m[tuple(x['edge'])]
        result=coherent.evaluate(obs,aud,b,substitute,24000)
        for k in ('flow_depth','material_depth'):
            if json.loads(json.dumps(result[k]))!=solved[s.key][k]:raise ValueError('coherent control differs')
        cases.append(dict(key=s.key,measurement=measurement,region_flow=result['flow_estimated_depth']))
        print(s.key, result['flow_estimated_depth']['strict'],
              result['flow_estimated_depth'].get('joint',{}).get('actor_interval125'),flush=True)
    if len(cases)!=2:raise ValueError('scope differs')
    depths=[x for c in cases for x in c['measurement']['depths']]
    pairs=[x for c in cases for x in c['measurement']['pairs']]
    summary=dict(rows=len(depths),pairs=len(pairs),
        depth_coverage=sum(x['interval'][0]<=x['exact']<=x['interval'][1] for x in depths),
        depth_median_error_m={k:float(np.median([abs(x[k]-x['exact']) for x in depths])) for k in ('region','estimated')},
        depth_p90_error_m={k:float(np.quantile([abs(x[k]-x['exact']) for x in depths],.9)) for k in ('region','estimated')})
    for k in ('flow_depth','flow_estimated_depth','flow_region_depth'):
        err=[np.linalg.norm(np.asarray(x['values'][k]['delta'])-x['truth']) for x in pairs if x['values'][k] is not None]
        summary[k]=dict(measured=len(err),median_error_m=float(np.median(err)),p90_error_m=float(np.quantile(err,.9)))
    arms=[c['region_flow'] for c in cases]
    summary['strict']=sum(x['strict'] for x in arms);summary['runs']=sum(x['runs'] for x in arms)
    gate=dict(strict=summary['strict']==summary['runs'],truth=False)
    if all('joint' in x for x in arms):
        for k in ('actor_interval125','midpoint500'):
            summary[k]={n:sum(x['joint'][k][n] for x in arms) for n in ('tp','fp','fn')}
        gate['truth']=summary['actor_interval125']==summary['midpoint500']==dict(tp=4,fp=0,fn=0)
    decision='region_scale_qualified' if all(gate.values()) else 'region_scale_reject'
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,decision=decision))
    print(json.dumps(dict(summary=summary,gate=gate,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
