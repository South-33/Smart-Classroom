"""Anonymous directional bounds with the prior 20% contamination budget."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    anonymous_height_admission as anonymous, correlated_transfer as transfer,
    ground_region_capacity as region, hybrid_local_runs as hybrid,
    local_link_evidence as local, path_continuity as pc,
    relative_ground_motion as relative, side_free_runs as runs,
    surface_height_capacity as height, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def trimmed_upper(upper,pixel_count):
    # At most floor(N/5) of all mask pixels can belong to another actor
    # under the prior 80% credit assumption. Missing ray hits cannot increase
    # that absolute count. Use an order statistic, not interpolated quantile.
    rank=pixel_count//5
    if len(upper)<10 or len(upper)<=rank:return None
    return np.partition(upper,rank,axis=0)[rank]+1e-9


def support(pixels,xyz,shape,cal,radius,n):
    if not len(pixels):return None
    z=xyz[:,2].astype(np.float64)
    if np.any(z<height.EDGES[0]) or np.any(z>height.EDGES[-1]):raise ValueError('height range differs')
    band=np.clip(np.searchsorted(height.EDGES,z,side='right')-1,0,len(radius)-1)
    _,w=shape;origin,f,r,u,c,k=cal
    q=(np.column_stack((pixels%w,pixels//w))+.5-c)/k
    rays=f+q[:,0,None]*r-q[:,1,None]*u
    dz=rays[:,2];flat=np.abs(dz)<1e-12;safe=np.where(flat,1.,dz)
    a=(z-.001-origin[2])/safe;b=(z+.001-origin[2])/safe
    low=np.maximum(0,np.minimum(a,b));high=np.minimum(region.RANGE,np.maximum(a,b))
    low[flat]=0;high[flat]=np.where((z[flat]-.001<=origin[2])&(z[flat]+.001>=origin[2]),region.RANGE,-1)
    good=high>=low
    x=origin[:2]+low[good,None]*rays[good,:2];y=origin[:2]+high[good,None]*rays[good,:2]
    upper=np.maximum(x@region.NORMALS.T,y@region.NORMALS.T)+radius[band[good],None]
    return trimmed_upper(upper,n)


def measure(data,rows,cameras,hits,radius):
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    by=anonymous.union_hits(hits);result=[]
    for r in rows:
        i=r['index'];role=r['camera_role'];key=role,r['frame_index']
        mask=unpack(data['masks'][i],shape).ravel();n=int(mask.sum())
        p,z=by.get(key,(np.empty(0,np.int32),np.empty((0,3),np.float32)))
        keep=mask[p];p=p[keep];z=z[keep]
        b=support(p,z,shape,cal[role],radius,n)
        poly=region.region(b) if b is not None else np.empty((0,2))
        result.append(dict(row=i,pixels=n,hits=len(p),bounds=b.tolist() if b is not None else None,
            area=region.area(poly),nonempty=bool(len(poly))))
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior=load('anonymous_raw');acq=load('evidence_raw');material=load('material_map_raw')
    trained=load('calibration_raw')
    if prior['geometry_gate'] or not trained['gate'] or trained['coupled'] or trained['mode']!='flow_region_depth':
        raise ValueError('control differs')
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    evidence={tuple(c['key']):c for c in acq['cases']}
    workers={tuple(c['key']):c['worker_files'] for c in material['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes={s.key:s for s in co.scenes};radius=np.asarray(f['radius'])
    if len(evidence)!=6 or set(evidence)!={tuple(c['key']) for c in prior['cases']}:
        raise ValueError('scope differs')
    cases=[];out=Path(f['result_path']).parent;cv2.setNumThreads(1);decode_open=True
    for c in prior['cases']:
        key=tuple(c['key']);a=evidence[key];s=scenes[key]
        if files[a['evidence_path']]!=a['evidence_sha256'] or files[c['source']]!=c['sha256']:
            raise ValueError('evidence differs')
        e=json.loads(Path(a['evidence_path']).read_bytes())
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            x=json.loads(checkpoint.read_bytes())
            if x['freeze_sha256']!=digest or tuple(x['key'])!=key:raise ValueError('checkpoint differs')
        else:
            data=co.observations(s);credit=co.audit(s,data)
            if e['rows']!=v.observation_index(data,s.source.fps) or e['credits']!=credit['credits'] or e['observation_binding']!=data['binding']:
                raise ValueError('observations differ')
            variants,_=v.variants(s,data,credit);spec=json.loads(Path(specs[key]).read_bytes())
            if any(files.get(k)!=h for k,h in a['worker_files'].items()):raise ValueError('worker differs')
            meta=Path(next(k for k in a['worker_files'] if k.endswith('/result.json')))
            old=next(k for k in workers[key] if k.endswith('/result.json'))
            if files[old]!=workers[key][old]:raise ValueError('prior worker differs')
            hits=height.read_hits(meta.parent,json.loads(meta.read_bytes()),*variants['visible_exact'],
                json.loads(Path(old).read_bytes()))
            records=measure(data,e['rows'],spec['cameras'],hits,radius)
            report=anonymous.audit(data,e,spec,records,hits,radius)
            old_rows=json.loads(Path(c['source']).read_bytes())['records']
            if [(r['pixels'],r['hits']) for r in records]!=[(r['pixels'],r['hits']) for r in old_rows]:
                raise ValueError('anonymous pixel census differs')
            a0=report['groups']['admitted'];ids=sorted(map(int,e['exact']))
            geometry_ok=a0['rows']==a0['nonempty']==a0['covered'] and not a0['wrong_side']
            link_report=None;decoded=None
            if geometry_ok:
                # Unadmitted rows are not used by this controlled decoder
                # comparison. Preserve their array slots for legacy code.
                b=[r['bounds'] if r['bounds'] is not None else e['bounds'][i]
                   for i,r in enumerate(records)]
                short,possible=local.candidates(ids,e['rows'],b,e['dt'])
                desired=runs.edges(runs.merge(e)[0]);owners=e['credits']
                link_report=dict(desired=len(desired),retained=len(desired&set(possible)),
                    wrong_owner=sum(owners[i][0]!=owners[j][0] for i,j in possible),
                    possible=len(possible),temporal=len(short))
                if decode_open:
                    changed=dict(e,bounds=b)
                    measured,n=local.measure(s,data,changed,spec['cameras'],possible)
                    changed,pairs,diagnostic=hybrid.prepare(changed,measured)
                    count=0
                    for _ in pc.path_candidates(changed['groups'],e['rows'],e['dt']):
                        count+=1
                        if count>500:break
                    result=dict(score=dict(scored=False,reason='mixed_or_excessive_fragments'))
                    if not diagnostic['mixed_runs'] and count<=500 and diagnostic['runs']<=12:
                        result=runs.evaluate(changed,pairs,trained['scale'],trained['calibration'])
                    decoded=dict(audit=diagnostic,candidate_paths=count,frame_pairs=n,records=measured,
                        groups=changed['groups'],**result)
            x=dict(freeze_sha256=digest,key=key,records=records,report=report,
                   geometry_ok=geometry_ok,links=link_report,decoded=decoded)
            publish(checkpoint,x)
        score=x['decoded']['score'] if x['decoded'] is not None else None
        decode_open=decode_open and x['geometry_ok'] and score is not None and transfer.passes(score,key[1])
        cases.append(dict(key=key,groups=x['report']['groups'],duplicates=x['report']['duplicates'],
            geometry_ok=x['geometry_ok'],links=x['links'],score=score,
            local_audit=x['decoded']['audit'] if x['decoded'] is not None else None,
            source=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        print(key,'geometry',x['geometry_ok'],'admitted',x['report']['groups']['admitted'],
              'links',x['links'],'score',score,flush=True)
    geometry_gate=all(c['geometry_ok'] for c in cases)
    gate=geometry_gate and decode_open and len(cases)==6
    summary=dict(groups={k:{n:sum(c['groups'][k][n] for c in cases) for n in
        ('rows','supported','nonempty','covered','definite','wrong_side')} for k in cases[0]['groups']},
        duplicates={k:{n:sum(c['duplicates'][k][n] for c in cases) for n in
        ('total','possible','unsupported')} for k in cases[0]['duplicates']},
        scores={k:{n:sum(c['score'][k][n] for c in cases if c['score'] is not None and c['score']['scored'])
            for n in ('tp','fp','fn')} for k in ('actor_interval125','midpoint500')})
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],cases=cases,
        summary=summary,geometry_gate=geometry_gate,gate=gate,
        decision='trimmed_anonymous_geometry_qualified' if gate else 'trimmed_anonymous_geometry_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
