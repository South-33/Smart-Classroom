"""Compare separate and shared-reference pose evaluations on one frozen scene."""
import json
from pathlib import Path
import subprocess
import time

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output'
FREEZE = P/'benchmark/receipts/pose-workflow-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def summarize(rows, actors, ticks, mesh_ticks):
    expected = {(a,t) for a in actors for t in ticks}
    if len(rows)!=len(expected) or {(r['actor'],r['tick']) for r in rows}!=expected:
        raise ValueError('incomplete actor/tick coverage')
    summary = {}
    for a in actors:
        group = [r for r in rows if r['actor']==a]
        mesh = [r for r in group if r['max_vertex_difference_m'] is not None]
        if {r['tick'] for r in mesh}!=set(mesh_ticks):
            raise ValueError('incomplete mesh coverage')
        summary[a] = dict(max_bone_difference=max(r['max_bone_difference'] for r in group),
            max_vertex_difference_m=max(r['max_vertex_difference_m'] for r in mesh),
            max_root_difference_m=max(r['max_root_difference_m'] for r in group),
            max_pose_change=max(r['pose_change_from_initial'] for r in group))
    return dict(actors=summary,passed=all(v['max_bone_difference']<=1e-4 and
        v['max_vertex_difference_m']<=1e-4 and v['max_root_difference_m']<=1e-4 and
        v['max_pose_change']>.01 for v in summary.values()))


def compare(separate, combined, actors, ticks, mesh_ticks):
    if set(separate)!=set(combined):
        raise ValueError('mechanism membership differs')
    return {name:dict(exact_rows=rows==combined[name],
        separate=summarize(rows,actors,ticks,mesh_ticks),
        combined=summarize(combined[name],actors,ticks,mesh_ticks)) for name,rows in separate.items()}


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    d=read_bound(Path(f['draft_receipt_path']),b['draft_receipt_sha256'])
    spec=Path(d['source_spec_path'])
    content=read_bound(spec,d['source_spec_sha256'])
    actors=[a['actor_id'] for a in content['actors']]
    ticks=range(89)
    mesh_ticks={0,1,39,47,49,50,60,88}
    blender=discover_blender()
    OUT.mkdir(parents=True,exist_ok=True)
    cases={}
    for name,mechanisms in [('separate_nla',['owned_strip']),('separate_basis',['sampled_basis']),
                             ('combined',['owned_strip','sampled_basis'])]:
        raw=OUT/(name+'.json')
        if raw.exists():
            raise FileExistsError(raw)
        started=time.perf_counter()
        with (OUT/(name+'.log')).open('wb') as log:
            subprocess.run([str(blender),'--background','--factory-startup','--python-exit-code','1','--python',
                str(Path(__file__).with_name('worker.py')),'--','--renderer',str(P/'training/rendered_observation_blender.py'),
                '--spec',str(spec),'--result',str(raw),'--mechanisms',*mechanisms],stdout=log,stderr=subprocess.STDOUT,check=True)
        cases[name]=dict(wall_seconds=time.perf_counter()-started,sha256=sha256_file(raw),**json.loads(raw.read_bytes()))
        print(name,cases[name]['wall_seconds'],flush=True)
    separate={**cases['separate_nla']['rows'],**cases['separate_basis']['rows']}
    comparisons=compare(separate,cases['combined']['rows'],actors,ticks,mesh_ticks)
    historical=read_bound(Path(f['historical_result_path']),b['historical_result_sha256'])['summary']['positive']
    replay=comparisons['owned_strip']['separate']
    previous_reproduced=historical['actors']==replay['actors'] and historical['passed']==replay['passed']
    old=cases['separate_nla']['wall_seconds']+cases['separate_basis']['wall_seconds']
    new=cases['combined']['wall_seconds']
    accepted=previous_reproduced and all(v['exact_rows'] for v in comparisons.values()) and new<old*.9
    summary=dict(comparisons=comparisons,previous_reproduced=previous_reproduced,
        separate_wall_seconds=old,combined_wall_seconds=new,wall_reduction_fraction=1-new/old,
        cases={k:{n:v for n,v in c.items() if n!='rows'} for k,c in cases.items()})
    publish(RESULT,dict(bindings=b,summary=summary,decision='shared_pose_reference_accepted' if accepted else 'shared_pose_reference_rejected'))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
