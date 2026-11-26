"""Training-only shape-capacity comparison using saved material and ray maps.

Separate correspondence from depth scale. Surface-depth controls are
privileged and do not constitute an observable runtime model.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    material_map_capacity as material, region_scaled_motion as scaled,
    relative_ground_motion as relative, surface_height_capacity as height,
    velocity_support_capacity as velocity, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


MODES=('flow_region_depth','flow_region_surface_support','flow_surface_depth',
       'material_region_depth','material_surface_depth')


def surface_pairs(pairs,hit,shape,cal):
    """Retain only pairs whose source pixel has a verified visible mesh hit."""
    src,dst=pairs;p,xyz=hit;w=shape[1]
    if not len(p) or not len(src):return src[:0],dst[:0],np.empty(0)
    flat=(np.floor(src[:,1])*w+np.floor(src[:,0])).astype(np.intp)
    k=np.searchsorted(p,flat);safe=np.minimum(k,len(p)-1)
    good=(k<len(p))&(p[safe]==flat)
    depth=(xyz[safe[good]]-cal[0])@cal[1]
    if np.any(depth<=0) or not np.isfinite(depth).all():raise ValueError('invalid surface depth')
    return src[good],dst[good],depth


def surface_translation(src,dst,scale,cal):
    """Same perspective/Huber fit as relative.translation, per-source depth."""
    if len(src)<10 or not np.isfinite(scale).all() or np.any(scale<=0):return None
    _,f,r,u,center,focal=cal
    a=(src-center)/focal;z=(dst-center)/focal
    a[:,1]*=-1;z[:,1]*=-1
    mat=np.stack([r[:2]-z[:,0,None]*f[:2],u[:2]-z[:,1,None]*f[:2]],axis=1)
    target=(z-a)*scale[:,None];weight=np.ones(len(src))
    for _ in range(4):
        aw=mat*np.sqrt(weight[:,None,None]);yw=target*np.sqrt(weight[:,None])
        m=aw.reshape(-1,2);y=yw.ravel()
        sol,_,rank,s=np.linalg.lstsq(m,y,rcond=None)
        if rank!=2 or not np.isfinite(sol).all():return None
        error=np.linalg.norm(mat@sol-target,axis=1)
        delta=max(float(np.median(scale))/focal,1.4826*np.median(error))
        weight=np.minimum(1,delta/np.maximum(error,1e-12))
    return sol,float(s[0]/s[-1])


def bidirectional(a,b,fw,bw,cal):
    counts=(len(fw[0]),len(bw[0]))
    if any(n<10 or n<.2*total for n,total in zip(counts,(a.sum(),b.sum()),strict=True)):
        return None
    x=surface_translation(*fw,cal);y=surface_translation(*bw,cal)
    if x is None or y is None:return None
    return dict(delta=((x[0]-y[0])/2).tolist(),condition=max(x[1],y[1]),
                cycle_m=float(np.linalg.norm(x[0]+y[0])),support=list(counts))


def measure(scene,data,e,spec,hits,maps):
    rows=e['rows'];shape=tuple(data['shape']);b=np.asarray(e['bounds'])
    cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
    ids=[i for g in e['groups'] for i in g]
    intervals={i:scaled.depth_interval(b[i],cal[rows[i]['camera_role']]) for i in ids}
    if any(x is None for x in intervals.values()):raise ValueError('empty region')
    depth={i:sum(x)/2 for i,x in intervals.items()}
    masks={i:unpack(data['masks'][i],shape) for i in ids}
    frames={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    last=None;result=[]
    for pair in e['pairs']:
        i,j=pair['edge'];r=rows[i]['camera_role'];t,u=rows[i]['frame_index'],rows[j]['frame_index']
        a,c=masks[i],masks[j]
        if (r,t,u)!=last:
            aa,bb=[cv2.imread(str(scene.source.folder/frames[r,k]),cv2.IMREAD_GRAYSCALE) for k in (t,u)]
            if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:raise ValueError('source image differs')
            fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None);last=(r,t,u)
        f=relative.flow_pairs(a,c,fw,bw);g=relative.flow_pairs(c,a,bw,fw)
        base=relative.bidirectional(a,c,f,g,cal[r],depth[i],depth[j])
        if base!=pair['flow_region_depth']:raise ValueError('prior flow replay differs')
        p=relative.material_pairs(a,c,maps[r][t,u],shape)
        q=relative.material_pairs(c,a,maps[r][u,t],shape)
        h1=hits[r,t,e['credits'][i][0]];h2=hits[r,u,e['credits'][j][0]]
        sf=surface_pairs(f,h1,shape,cal[r]);sg=surface_pairs(g,h2,shape,cal[r])
        sp=surface_pairs(p,h1,shape,cal[r]);sq=surface_pairs(q,h2,shape,cal[r])
        values=dict(flow_region_depth=base,
            flow_region_surface_support=relative.bidirectional(a,c,sf[:2],sg[:2],cal[r],depth[i],depth[j]),
            flow_surface_depth=bidirectional(a,c,sf,sg,cal[r]),
            material_region_depth=relative.bidirectional(a,c,sp[:2],sq[:2],cal[r],depth[i],depth[j]),
            material_surface_depth=bidirectional(a,c,sp,sq,cal[r]))
        result.append(dict(edge=[i,j],exact=pair['exact'],values=values))
    return result


def evaluate(e,pairs,mode):
    # Reuse the frozen shape and legal whole-run velocity mechanism.
    item=dict(e,pairs=[dict(edge=x['edge'],exact=x['exact'],flow_region_depth=x['values'][mode]) for x in pairs])
    parts,stats,failures,over=velocity.prepare(item)
    name='legal_run_velocity'
    result=velocity.evaluate(item,parts[name],stats[name],failures[name])
    exact={int(i):np.asarray(p) for i,p in e['exact'].items()}
    endpoint=[float(np.linalg.norm(s.end_shift-(exact[s.rows[-1]]-exact[s.rows[0]])))
              for group in parts[name] for s in group if len(s.rows)>1]
    errors=[float(np.linalg.norm(np.asarray(x['values'][mode]['delta'])-x['exact']))
            for x in pairs if x['values'][mode] is not None]
    return result,dict(measured=len(errors),errors_m=errors,segment_endpoint_errors_m=endpoint,over_speed=over)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(name):return json.loads(Path(f[name]).read_bytes())
    acq=load('evidence_raw');prior=load('prior_raw')
    if not acq['gate']:raise ValueError('evidence gate failed')
    baseline={tuple(c['key']):c for c in prior['arms']['legal_run_velocity']}
    sources={tuple(c['key']):c for c in acq['cases']}
    materials={tuple(c['key']):c for c in load('material_raw')['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    scenes=[s for s in co.scenes if s.key in sources]
    if len(scenes)!=6 or {s.key[0] for s in scenes}!={'continuation-00','continuation-02'}:
        raise ValueError('training extent differs')
    cv2.setNumThreads(1);out=Path(f['result_path']).parent
    cases={m:[] for m in MODES};measurements={m:[] for m in MODES};evidence=[];scene_receipts=[]
    for s in scenes:
        c=sources[s.key];ep=c['evidence_path']
        if files[ep]!=c['evidence_sha256']:raise ValueError('evidence differs')
        e=json.loads(Path(ep).read_bytes());evidence.append(e)
        checkpoint=out/('-'.join(s.key)+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest:raise ValueError('checkpoint differs')
            results=saved['results'];measured=saved['measurements'];pairs=saved['pairs']
        else:
            data=co.observations(s);audit=co.audit(s,data);variants,_=v.variants(s,data,audit)
            if (e['observation_binding']!=data['binding'] or e['rows']!=v.observation_index(data,s.source.fps)
                    or e['credits']!=audit['credits']):raise ValueError('source evidence differs')
            mat=materials[s.key]['worker_files'];surface=c['worker_files']
            if any(files.get(p)!=h for p,h in {**mat,**surface}.items()):raise ValueError('worker binding differs')
            mp=Path(next(p for p in mat if p.endswith('/result.json')))
            hp=Path(next(p for p in surface if p.endswith('/result.json')))
            meta=json.loads(mp.read_bytes());height_meta=json.loads(hp.read_bytes())
            hits=height.read_hits(hp.parent,height_meta,*variants['visible_exact'],meta)
            maps={r:material.read_maps(mp.parent/(r+'.npz'),len(meta['frames'][r]),int(np.prod(data['shape'])))
                  for r in ('inside','outside')}
            spec=json.loads(Path(specs[s.key]).read_bytes())
            pairs=measure(s,data,e,spec,hits,maps)
            results={};measured={}
            for m in MODES:results[m],measured[m]=evaluate(e,pairs,m)
            publish(checkpoint,dict(freeze_sha256=digest,results=results,measurements=measured,pairs=pairs))
        if json.loads(json.dumps(results['flow_region_depth']))!=baseline[s.key]:
            raise ValueError('legal flow case replay differs')
        for m in MODES:
            cases[m].append(velocity.canonicalize(results[m]));measurements[m].append(measured[m])
        scene_receipts.append(dict(key=s.key,path=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        print(s.key,{m:(measured[m]['measured'],results[m].get('target_supported'),
              results[m].get('unresolved_paths')) for m in MODES},flush=True)
    summary={}
    for m in MODES:
        result=velocity.summarize(cases[m],evidence)
        x=measurements[m];errors=[y for a in x for y in a['errors_m']]
        drift=[y for a in x for y in a['segment_endpoint_errors_m']]
        result['motion']=dict(measured=len(errors),over_speed=sum(a['over_speed'] for a in x),
            median_m=float(np.median(errors)),p90_m=float(np.quantile(errors,.9)),
            endpoint_median_m=float(np.median(drift)),endpoint_p90_m=float(np.quantile(drift,.9)),
            endpoint_max_m=float(np.max(drift)))
        summary[m]=result
        print(m,result['gate'],result['exact_partitions'],result['scores'],result['motion'],flush=True)
    passing=[m for m,x in summary.items() if x['gate']]
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,scene_receipts=scene_receipts,passing=passing,
        decision='material_motion_shape_capacity_qualified' if any(m.startswith('material') for m in passing)
        else 'material_motion_shape_capacity_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
