"""Replay-only synthetic detector-mask/ray-hit intersections.

Privileged human validity and XYZ, never an observable model input. Acquisition
uses the original source and ray-census checks. Replay binds the captured bytes
and measurement context; it does not authorize a new pixel measurement.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    anonymous_height_admission as anonymous, ground_region_capacity as region,
    relative_ground_motion as relative, surface_height_capacity as height,
    trimmed_height_geometry as trimmed, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def intersect(data, rows, hits):
    shape=tuple(data['shape']);by=anonymous.union_hits(hits)
    pixels=[];xyz=[];counts=[];offsets=[0]
    for r in rows:
        i=r['index'];mask=unpack(data['masks'][i],shape).ravel()
        p,z=by.get((r['camera_role'],r['frame_index']),(np.empty(0,np.int32),np.empty((0,3),np.float32)))
        keep=mask[p];pixels.append(p[keep]);xyz.append(z[keep]);counts.append(int(mask.sum()))
        offsets.append(offsets[-1]+int(keep.sum()))
    return np.asarray(offsets,np.int64),np.asarray(counts,np.int32),np.concatenate(pixels),np.concatenate(xyz)


def write(path, binding, arrays):
    offsets,counts,pixels,xyz=arrays
    metadata=np.asarray(json.dumps(binding,allow_nan=False))
    if path.exists():
        raise FileExistsError(path)
    temporary=path.with_suffix('.tmp.npz')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream,metadata=metadata,offsets=offsets,counts=counts,pixels=pixels,xyz=xyz)
    temporary.rename(path)


def read(path, expected_sha256, binding):
    if sha256_file(path)!=expected_sha256:
        raise ValueError('intersection cache digest differs')
    with np.load(path,allow_pickle=False) as f:
        if json.loads(f['metadata'].item())!=binding:
            raise ValueError('intersection context differs')
        o,n,p,z=(f[k] for k in ('offsets','counts','pixels','xyz'))
    h,w=binding['shape']
    if (o.dtype!=np.int64 or n.dtype!=np.int32 or p.dtype!=np.int32 or z.dtype!=np.float32 or
            o.shape!=(len(n)+1,) or len(n)!=binding['rows'] or o[0]!=0 or o[-1]!=len(p) or
            z.shape!=(len(p),3) or np.any(np.diff(o)<0) or np.any(np.diff(o)>n) or
            np.any((n<0)|(n>h*w)) or np.any((p<0)|(p>=h*w)) or not np.isfinite(z).all()):
        raise ValueError('intersection extent differs')
    for lo,hi in zip(o[:-1],o[1:],strict=True):
        if np.any(np.diff(p[lo:hi])<=0):
            raise ValueError('intersection pixel order differs')
    return o,n,p,z


def replay(arrays, rows, shape, cameras, radius, mode):
    o,n,p,z=arrays;cal={r:relative.basis(c,shape) for r,c in cameras.items()};records=[]
    for i,r in enumerate(rows):
        a,b=o[i:i+2];pp,zz=p[a:b],z[a:b];count=int(n[i]);c=cal[r['camera_role']]
        if mode=='trimmed':
            bounds=trimmed.support(pp,zz,shape,c,radius,count)
        elif mode=='height':
            bounds=height.height_support(pp,zz,shape,c,radius,'height') if len(pp)>=10 and len(pp)>=.2*count else None
        else:
            raise ValueError('unsupported replay mode')
        poly=region.region(bounds) if bounds is not None else np.empty((0,2))
        records.append(dict(row=i,pixels=count,hits=len(pp),bounds=bounds.tolist() if bounds is not None else None,
                            area=region.area(poly),nonempty=bool(len(poly))))
    return records


def compare(actual, expected):
    if len(actual)!=len(expected):
        raise ValueError('geometry row extent differs')
    for a,b in zip(actual,expected,strict=True):
        if a!=b:
            raise ValueError('geometry replay differs: '+str(a['row']))


def historical_geometry(records):
    """Historical audit enriches the measured records with privileged fields."""
    keys=('row','pixels','hits','bounds','area','nonempty')
    return [{k:r[k] for k in keys} for r in records]


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:
            raise ValueError('binding differs: '+p)
    def load(p):
        return json.loads(Path(p).read_bytes())
    def bound(p,h):
        if files[p]!=h:
            raise ValueError('case binding differs: '+p)
        return load(p)
    old=load(f['control_freeze']);prior=load(old['result_path']);acq=load(old['evidence_raw']);material=load(old['material_map_raw'])
    anonymous_raw=load(old['anonymous_raw'])
    co=v.NativeMaskCohort(Path(old['cohort']),files[old['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    scenes={s.key:s for s in co.scenes};specs={tuple(c['key']):c['spec_path'] for c in load(old['cohort'])['rows']}
    evidence={tuple(c['key']):c for c in acq['cases']};workers={tuple(c['key']):c['worker_files'] for c in material['cases']}
    controls={tuple(c['key']):c for c in anonymous_raw['cases']};radius=np.asarray(old['radius']);out=Path(f['result_path']).parent
    if len(prior['cases'])!=6 or set(evidence)!=set(controls) or set(evidence)!={tuple(c['key']) for c in prior['cases']}:
        raise ValueError('scope differs')
    cv2.setNumThreads(1);cases=[]
    for c in prior['cases']:
        key=tuple(c['key']);a=evidence[key];s=scenes[key];e=bound(a['evidence_path'],a['evidence_sha256']);expected=bound(c['source'],c['sha256'])['records'];ctl=controls[key]
        other=bound(ctl['source'],ctl['sha256'])['records'];spec=load(specs[key])
        if any(files.get(k)!=h for k,h in a['worker_files'].items()):
            raise ValueError('worker differs')
        meta=Path(next(k for k in a['worker_files'] if k.endswith('/result.json')));previous=next(k for k in workers[key] if k.endswith('/result.json'))
        old_meta=bound(previous,workers[key][previous]);start=time.perf_counter()
        data=co.observations(s);credit=co.audit(s,data)
        if e['rows']!=v.observation_index(data,s.source.fps) or e['credits']!=credit['credits'] or e['observation_binding']!=data['binding']:
            raise ValueError('observations differ')
        variants,_=v.variants(s,data,credit);hits=height.read_hits(meta.parent,load(meta),*variants['visible_exact'],old_meta)
        setup=time.perf_counter()-start;shape=tuple(map(int,data['shape']));rows=e['rows']
        start=time.perf_counter();direct=trimmed.measure(data,rows,spec['cameras'],hits,radius);direct_time=time.perf_counter()-start
        compare(direct,historical_geometry(expected))
        start=time.perf_counter();direct_height=anonymous.measure(data,rows,spec['cameras'],hits,radius);height_time=time.perf_counter()-start
        compare(direct_height,historical_geometry(other))
        binding=dict(schema=1,scope='privileged_consumed_synthetic_replay_only',freeze_sha256=digest,key=list(key),shape=list(shape),rows=len(rows),
                     observation_binding=e['observation_binding'],evidence_sha256=a['evidence_sha256'],spec_sha256=files[specs[key]],worker_files=a['worker_files'],prior_worker_sha256=files[previous])
        p=out/('-'.join(key)+'.npz');start=time.perf_counter();arrays=intersect(data,rows,hits);write(p,binding,arrays);cache_sha=sha256_file(p);build=time.perf_counter()-start
        start=time.perf_counter();loaded=read(p,cache_sha,binding);read_time=time.perf_counter()-start
        if not all(np.array_equal(a,b) for a,b in zip(arrays,loaded,strict=True)):
            raise ValueError('intersection bytes differ')
        start=time.perf_counter();compare(replay(loaded,rows,shape,spec['cameras'],radius,'trimmed'),direct);replay_trim=time.perf_counter()-start
        start=time.perf_counter();compare(replay(loaded,rows,shape,spec['cameras'],radius,'height'),direct_height);replay_height=time.perf_counter()-start
        report=dict(key=key,rows=len(rows),hits=len(loaded[2]),bytes=p.stat().st_size,source=p.as_posix(),sha256=cache_sha,binding=binding,
                    seconds=dict(setup=setup,direct_trimmed=direct_time,direct_height=height_time,build=build,read=read_time,replay_trimmed=replay_trim,replay_height=replay_height))
        cases.append(report);print(key,report['rows'],report['hits'],report['seconds'],flush=True)
    summary={k:sum(c[k] for c in cases) for k in ('rows','hits','bytes')};summary['seconds']={k:sum(c['seconds'][k] for c in cases) for k in cases[0]['seconds']}
    t=summary['seconds'];summary['repeat_speedup']=(t['setup']+t['direct_trimmed'])/(t['read']+t['replay_trimmed'])
    gate=summary['rows']==1319 and summary['repeat_speedup']>=2
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],cases=cases,summary=summary,gate=gate,
            decision='surface_intersection_replay_qualified' if gate else 'surface_intersection_replay_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
