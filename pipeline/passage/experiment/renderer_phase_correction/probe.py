"""Validate a single owned animation strip against direct action sampling."""
import json
from pathlib import Path
import subprocess

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output'
FREEZE = P/'benchmark/receipts/renderer-phase-correction-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def summarize(rows):
    if not rows or len({(r['actor'],r['tick']) for r in rows})!=len(rows):
        raise ValueError('invalid pose sample membership')
    by_actor = {}
    for actor in sorted({r['actor'] for r in rows}):
        group = [r for r in rows if r['actor']==actor]
        if {r['tick'] for r in group}!=set(range(89)):
            raise ValueError('missing native ticks')
        vertices = [r['max_vertex_difference_m'] for r in group if r['max_vertex_difference_m'] is not None]
        if len(vertices)!=8:
            raise ValueError('missing mesh samples')
        by_actor[actor] = dict(max_bone_difference=max(r['max_bone_difference'] for r in group),
            max_vertex_difference_m=max(vertices),max_root_difference_m=max(r['max_root_difference_m'] for r in group),
            max_pose_change=max(r['pose_change_from_initial'] for r in group))
    passed = all(r['max_bone_difference']<=1e-4 and r['max_vertex_difference_m']<=1e-4 and
                 r['max_root_difference_m']<=1e-4 and r['max_pose_change']>.01 for r in by_actor.values())
    return dict(actors=by_actor,passed=passed)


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
    blender=discover_blender()
    OUT.mkdir(parents=True,exist_ok=True)
    results={}
    for name,key in [('positive','source'),('negative','negative')]:
        spec=Path(d[key+'_spec_path'])
        content=read_bound(spec,d[key+'_spec_sha256'])
        raw=OUT/(name+'.json')
        if raw.exists():
            raise FileExistsError(raw)
        with (OUT/(name+'.log')).open('wb') as log:
            subprocess.run([str(blender),'--background','--factory-startup','--python-exit-code','1','--python',
                str(Path(__file__).with_name('worker.py')),'--','--renderer',str(P/'training/rendered_observation_blender.py'),
                '--spec',str(spec),'--result',str(raw)],stdout=log,stderr=subprocess.STDOUT,check=True)
        x=json.loads(raw.read_bytes())
        if {r['actor'] for r in x['rows']}!={a['actor_id'] for a in content['actors']}:
            raise ValueError('actor membership differs')
        results[name]=dict(raw_sha256=sha256_file(raw),blender=x['blender'],**summarize(x['rows']))
        print(name,results[name],flush=True)
    publish(RESULT,dict(bindings=b,summary=results,decision='owned_strip_passed' if all(r['passed'] for r in results.values()) else 'owned_strip_rejected'))


if __name__=='__main__':
    main()
