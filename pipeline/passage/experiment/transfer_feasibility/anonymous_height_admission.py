"""Audit all-person surface height regions before owner-independent admission.

Use the exact ray-hit height of every visible human pixel in a detector mask,
not the credited actor's pixels. Ownership enters only the retrospective
geometry audit. Surface height and human-pixel validity remain privileged.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    ground_region_capacity as region, native_interval_capacity as native,
    relative_ground_motion as relative, surface_height_capacity as height,
    visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def union_hits(hits):
    by=defaultdict(list)
    for (role,tick,_),(p,z) in hits.items():
        if len(p):by[role,tick].append((p,z))
    out={}
    for key,parts in by.items():
        p=np.concatenate([x[0] for x in parts]);z=np.concatenate([x[1] for x in parts])
        order=np.argsort(p)
        if len(np.unique(p))!=len(p):raise ValueError('visible human pixels overlap')
        out[key]=p[order],z[order]
    return out


def measure(data,rows,cameras,hits,radius):
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    by=union_hits(hits);result=[]
    for r in rows:
        i=r['index'];role=r['camera_role'];key=role,r['frame_index']
        mask=unpack(data['masks'][i],shape).ravel()
        p,z=by.get(key,(np.empty(0,np.int32),np.empty((0,3),np.float32)))
        keep=mask[p];p=p[keep];z=z[keep];n=int(mask.sum())
        b=height.height_support(p,z,shape,cal[role],radius,'height') if len(p)>=10 and len(p)>=.2*n else None
        poly=region.region(b) if b is not None else np.empty((0,2))
        result.append(dict(row=i,pixels=n,hits=len(p),bounds=b.tolist() if b is not None else None,
            area=region.area(poly),nonempty=bool(len(poly))))
    return result


def duplicate_audit(rows,records,credits):
    """Overlap is only compatibility, never proof of identity."""
    by=defaultdict(list)
    for r in rows:by[r['frame_index']].append(r['index'])
    report={k:dict(total=0,possible=0,unsupported=0) for k in
            ('same_view_same_owner','same_view_distinct','cross_view_same_owner','cross_view_distinct')}
    pairs=[]
    for ids in by.values():
        for k,i in enumerate(ids):
            for j in ids[k+1:]:
                a,b=records[i],records[j]
                view='same_view' if rows[i]['camera_role']==rows[j]['camera_role'] else 'cross_view'
                # Compatibility is determined before owner is used to score.
                supported=a['nonempty'] and b['nonempty']
                possible=bool(len(region.region(np.asarray(b['bounds']),
                    initial=region.region(np.asarray(a['bounds']))))) if supported else False
                kind=view+('_same_owner' if credits[i][0]==credits[j][0] else '_distinct')
                report[kind]['total']+=1
                report[kind]['possible']+=possible
                report[kind]['unsupported']+=not supported
                pairs.append(dict(edge=[i,j],kind=kind,supported=supported,possible=possible))
    return report,pairs


def audit(data,e,spec,records,hits,radius):
    rows=e['rows'];credits=e['credits'];ids=set(map(int,e['exact']))
    canonical={i for g in native.owner_groups(rows,credits,data) for i in g}
    if not ids<=canonical:raise ValueError('admission control differs')
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
    actors={a['actor_id']:a['trajectory']['samples'] for a in spec['actors']}
    stats={k:dict(rows=0,supported=0,nonempty=0,covered=0,definite=0,wrong_side=0,areas=[])
           for k in ('admitted','low_credit','same_view_duplicate','cross_view_duplicate')}
    changed=0
    for r,x in zip(rows,records,strict=True):
        i=r['index'];owner,share=credits[i]
        kind='admitted' if i in ids else 'low_credit' if owner is None or share<.8 else (
            'cross_view_duplicate' if i in canonical else 'same_view_duplicate')
        s=stats[kind];s['rows']+=1
        b=np.asarray(x['bounds']) if x['bounds'] is not None else None
        s['supported']+=b is not None;s['nonempty']+=x['nonempty']
        if i in ids:
            # Reproduce the owned-height control, but never use it to build
            # the anonymous measurement or to choose a representative.
            p,z=hits[r['camera_role'],r['frame_index'],owner]
            mask=unpack(data['masks'][i],shape).ravel();keep=mask[p]
            old=height.height_support(p[keep],z[keep],shape,cal[r['camera_role']],radius,'height')
            if not np.array_equal(old,np.asarray(e['bounds'][i])):
                raise ValueError('owned-height replay differs')
            changed+=b is None or not np.array_equal(b,old)
        covered=side=None
        if x['nonempty']:
            poly=region.region(b);s['areas'].append(x['area'])
            side='inside' if poly[:,1].min()>0 else 'outside' if poly[:,1].max()<0 else None
            s['definite']+=side is not None
            if owner is not None:
                p=np.asarray(actors[owner][r['frame_index']]['position_m'][:2])
                covered=bool(np.all(p@region.NORMALS.T<=b+1e-8))
                s['covered']+=covered
                s['wrong_side']+=side is not None and side!=('inside' if p[1]>0 else 'outside')
        x.update(audit_kind=kind,covered=covered,side=side,credit=share,
                 confidence=float(data['confidence'][i]))
    for s in stats.values():
        values=s.pop('areas');s['median_area']=float(np.median(values)) if values else None
    overlaps,pairs=duplicate_audit(rows,records,credits)
    return dict(groups=stats,changed_admitted=changed,duplicates=overlaps,pairs=pairs)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior=load('hybrid_raw')
    if not prior['gate']:raise ValueError('control differs')
    acq=load('evidence_raw');material=load('material_map_raw')
    evidence={tuple(c['key']):c for c in acq['cases']}
    workers={tuple(c['key']):c['worker_files'] for c in material['cases']}
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes={s.key:s for s in co.scenes};radius=np.asarray(f['radius'])
    if len(evidence)!=6 or set(evidence)!={tuple(c['key']) for c in prior['cases']}:
        raise ValueError('scope differs')
    cases=[];out=Path(f['result_path']).parent;cv2.setNumThreads(1)
    for c in prior['cases']:
        key=tuple(c['key']);a=evidence[key];s=scenes[key]
        if files[a['evidence_path']]!=a['evidence_sha256']:raise ValueError('evidence differs')
        e=json.loads(Path(a['evidence_path']).read_bytes())
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            x=json.loads(checkpoint.read_bytes())
            if x['freeze_sha256']!=digest or tuple(x['key'])!=key:raise ValueError('checkpoint differs')
        else:
            data=co.observations(s);credit=co.audit(s,data)
            if e['rows']!=v.observation_index(data,s.source.fps) or e['credits']!=credit['credits'] or e['observation_binding']!=data['binding']:
                raise ValueError('observation differs')
            variants,_=v.variants(s,data,credit);spec=json.loads(Path(specs[key]).read_bytes())
            if any(files.get(k)!=h for k,h in a['worker_files'].items()):raise ValueError('worker differs')
            meta=Path(next(k for k in a['worker_files'] if k.endswith('/result.json')))
            old=next(k for k in workers[key] if k.endswith('/result.json'))
            if files[old]!=workers[key][old]:raise ValueError('prior worker differs')
            hits=height.read_hits(meta.parent,json.loads(meta.read_bytes()),*variants['visible_exact'],
                json.loads(Path(old).read_bytes()))
            records=measure(data,e['rows'],spec['cameras'],hits,radius)
            report=audit(data,e,spec,records,hits,radius)
            x=dict(freeze_sha256=digest,key=key,records=records,report=report)
            publish(checkpoint,x)
        cases.append(dict(key=key,groups=x['report']['groups'],changed_admitted=x['report']['changed_admitted'],
            duplicates=x['report']['duplicates'],source=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        print(key,x['report']['groups'],x['report']['duplicates'],flush=True)
    summary=dict(groups={k:{n:sum(c['groups'][k][n] for c in cases) for n in
        ('rows','supported','nonempty','covered','definite','wrong_side')} for k in cases[0]['groups']},
        changed_admitted=sum(c['changed_admitted'] for c in cases),
        duplicates={k:{n:sum(c['duplicates'][k][n] for c in cases) for n in
            ('total','possible','unsupported')} for k in cases[0]['duplicates']})
    a=summary['groups']['admitted'];d=summary['duplicates']
    geometry_gate=a['rows']==a['covered']==a['nonempty'] and not a['wrong_side']
    overlap_gate=all(x['total']==x['possible'] for k,x in d.items() if k.endswith('same_owner')) and not any(
        x['possible'] for k,x in d.items() if k.endswith('distinct'))
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],cases=cases,summary=summary,
        geometry_gate=geometry_gate,overlap_gate=overlap_gate,
        decision='anonymous_height_region_capacity_qualified' if geometry_gate else
        'anonymous_height_region_capacity_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
