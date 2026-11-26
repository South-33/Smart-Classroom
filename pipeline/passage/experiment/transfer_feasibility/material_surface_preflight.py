"""Qualify no-RGB material replay on the two frozen occupied-negative gaps."""
import argparse
import json
from pathlib import Path
import subprocess

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file


def route(pairs,actor,first,last,minimum,fraction):
    reachable={first}
    for p in sorted(pairs,key=lambda p:(p['last'],p['first'])):
        if p['first'] not in reachable:continue
        evidence=p['actors'][actor]
        if all(n['common']>=minimum and n['common']>=fraction*n['source_pixels']
               for n in evidence.values()):
            reachable.add(p['last'])
    return last in reachable


def measure(data,gap):
    first,last=gap['break_']['ticks'];actor=gap['owner']
    if (data['first'],data['last'],data['role'])!=(first,last,gap['role']) or not data['pose_replay']:
        raise ValueError('material source extent differs')
    frames=data['frames'];pairs=data['pairs']
    if [r['tick'] for r in frames]!=list(range(first,last+1)):
        raise ValueError('material frame clock differs')
    expected={(i,j) for i in range(first,last+1) for j in (i+1,i+2) if j<=last}
    if len(pairs)!=len(expected) or {(p['first'],p['last']) for p in pairs}!=expected:
        raise ValueError('material pair clock differs')
    counts=[x for r in frames for x in r['actors'].values()]
    pixels=sum(x['pixels'] for x in counts);hits=sum(x['ray_hits'] for x in counts)
    if not pixels or any(not 0<=x['ray_hits']<=x['pixels'] for x in counts):
        raise ValueError('material ray census differs')
    focus=[r['actors'][actor] for r in frames]
    if any(x['pixels']==0 for x in focus):raise ValueError('decisive visible gap changed')
    by={r['tick']:r['actors'] for r in frames}
    for p in pairs:
        for a,e in p['actors'].items():
            for name,t in (('forward',p['first']),('backward',p['last'])):
                x=e[name];c=by[t][a]
                if x['source_pixels']!=c['pixels'] or x['ray_hits']!=c['ray_hits'] or (
                        sum(x[k] for k in ('common','other_owner_projection','background_projection',
                                           'self_hidden','out_of_frame','absent'))!=x['ray_hits']):
                    raise ValueError('material pair accounting differs')
    minimum=min(x['ray_hits']/x['pixels'] for x in counts if x['pixels']>=16)
    max_error=max(x['max_reprojection_error_px'] for x in counts)
    gate=dict(ray_coverage=hits>=.9*pixels,per_instance_coverage=minimum>=.8,
              projection=max_error<=.01,topology=bool(data['topology']))
    return dict(pixels=pixels,ray_hits=hits,min_instance_coverage=minimum,max_projection_error_px=max_error,
                focus_pixels=sum(x['pixels'] for x in focus),focus_ray_hits=sum(x['ray_hits'] for x in focus),
                any_common_route=route(pairs,actor,first,last,1,0),
                fixed_common_route=route(pairs,actor,first,last,10,.2),gate=gate)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):
        raise ValueError('cohort bindings differ')
    blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']:raise ValueError('Blender path differs')
    gaps=json.loads(Path(f['gap_raw']).read_bytes())['cases']
    if len(gaps)!=2:raise ValueError('gap scope differs')
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    scenes={s.key:s for s in cohort.scenes}
    output=Path(f['result_path']).parent;cases=[]
    for gap in gaps:
        key=tuple(gap['key']);s=scenes[key]
        source_rows(s.source.folder,s.source.source_sha256)
        first,last=gap['break_']['ticks']
        folder=output/'scenes'/key[0]/key[1]
        checkpoint=folder/'checkpoint.json'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
                raise ValueError('material checkpoint differs')
            c=saved['case']
            if sha256_file(Path(c['worker_result']))!=c['worker_sha256']:
                raise ValueError('material worker bytes differ')
        else:
            folder.mkdir(parents=True,exist_ok=True)
            worker=folder/'surface'
            if worker.exists():raise FileExistsError('incomplete worker output; preserve for diagnosis: '+str(worker))
            with (folder/'blender.log').open('w',encoding='utf-8') as log:
                completed=subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                    '--python',f['worker'],'--','--renderer',f['renderer'],'--proxy',f['proxy'],
                    '--spec',specs[key],'--output',str(worker),'--role',gap['role'],
                    '--first',str(first),'--last',str(last)],stdout=log,stderr=subprocess.STDOUT,check=False)
            if completed.returncode:
                raise RuntimeError('material worker failed: '+str(folder/'blender.log'))
            raw=worker/'result.json';data=json.loads(raw.read_bytes())
            if data['spec_sha256']!=s.source.spec_sha256:raise ValueError('worker spec differs')
            c=dict(key=key,worker_result=raw.as_posix(),worker_sha256=sha256_file(raw),
                   blender=data['blender'],measurement=measure(data,gap))
            publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=c))
        cases.append(c);print(key,c['measurement'],flush=True)
    qualified=all(all(c['measurement']['gate'].values()) for c in cases)
    route_pass=all(c['measurement']['fixed_common_route'] for c in cases)
    decision=('material_source_unqualified' if not qualified else
              'material_gap_support_qualified' if route_pass else 'material_gap_support_insufficient')
    result=dict(freeze_sha256=digest,bindings=f['bindings'],cases=cases,decision=decision,
                summary=dict(qualified=qualified,fixed_routes=sum(c['measurement']['fixed_common_route'] for c in cases),
                             any_routes=sum(c['measurement']['any_common_route'] for c in cases),scenes=len(cases)))
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(decision=decision,summary=result['summary']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
