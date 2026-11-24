"""Run the frozen matched body paths through exact joint geometry gates."""
import json
import math
from pathlib import Path
import subprocess

from pipeline.passage.experiment.contact_stepping.contact_gate import summarize
from pipeline.passage.experiment.contact_stepping.joint_gate import finite,validate_manifest
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/body-paths-v1'
FREEZE=P/'benchmark/receipts/contact-body-paths-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def evaluate(folder,case,spec):
    names=[a['actor_id'] for a in spec['actors']]; count=len(spec['actors'][0]['trajectory']['samples']); roles=len(spec['cameras'])
    neutral=folder/'neutral/render-manifest.json'; original=json.loads(neutral.read_bytes()); assert original['spec_sha256']==case['spec_sha256']; assert finite(original)
    for i,row in enumerate(original['samples']):
        assert row['source_frame']==i and len(row['actors'])==len(names)
        for a,actor in zip(row['actors'],spec['actors'],strict=True):
            s=actor['trajectory']['samples'][i]; assert a['actor_id']==actor['actor_id'] and a['actor_present']==s['actor_present'] and abs(a['path_distance_m']-s['path_distance_m'])<1e-5 and math.dist(a['root_m'][:2],s['position_m'][:2])<1e-4 and abs(row['timestamp_ms']-s['timestamp_ms'])<.001
    assert len(original['samples'])==count
    schedules={}; found=True
    for name in names:
        q=folder/f'schedule-{name}.json'; n=folder/f'neutral-{name}.json'; data=json.loads(q.read_bytes()); assert finite(data) and finite(json.loads(n.read_bytes())); found &= data['schedule'] is not None
        schedules[name]=dict(schedule_sha256=h(q),neutral_sha256=h(n),diagnostic=data['diagnostic'],found=data['schedule'] is not None)
    result=dict(spec_sha256=case['spec_sha256'],neutral_manifest_sha256=h(neutral),schedules=schedules)
    if not found: return dict(**result,decision='reject_no_contact_schedule')
    manifest=folder/'render-manifest.json'; actual=json.loads(manifest.read_bytes()); assert finite(actual) and actual['spec_sha256']==case['spec_sha256']; validate_manifest(actual,original)
    contacts={}
    for name in names:
        q=folder/f'contacts-{name}.json'; data=json.loads(q.read_bytes()); assert finite(data); contacts[name]=dict(sha256=h(q),summary=summarize(data,count))
    path=folder/'boundaries.json'; rows=json.loads(path.read_bytes()); assert finite(rows) and [(r['tick'],r['camera_index']) for r in rows]==[(i,c) for i in range(count) for c in range(roles)]
    for i in range(count):
        first=rows[i*roles]; assert set(first['actors'])==set(names) and first['actor_surface_overlap_pairs']>=0 and isinstance(first['scenery'],list)
        for row in rows[i*roles+1:(i+1)*roles]: assert row['actors']==first['actors'] and row['actor_surface_overlap_pairs'] is None and row['scenery'] is None
    pairs=[dict(tick=r['tick'],pairs=r['actor_surface_overlap_pairs']) for r in rows if r['actor_surface_overlap_pairs']]
    scenery=[dict(tick=r['tick'],**q) for r in rows if r['scenery'] for q in r['scenery']]
    passed=not pairs and not scenery and all(q['summary']['passed'] for q in contacts.values())
    return dict(**result,manifest_sha256=h(manifest),boundary_sha256=h(path),contacts=contacts,actor_overlap_ticks=pairs,scenery_overlap_rows=scenery,camera_boundaries=len(rows),decision='await_independent_gait_review' if passed else 'reject_exact_geometry')


def main():
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']; assert not RESULT.exists() and h(Path(__file__))==b['helper_sha256']
    for p,d in b['files'].items(): assert h(Path(p))==d,p
    results={}
    for case in f['cases']:
        spec=read_bound(Path(case['spec_path']),case['spec_sha256']); folder=OUT/case['name']; geometry=folder/'geometry'; checkpoint=folder/'result.json'
        if not checkpoint.exists():
            with (folder/'blender.log').open('xb') as log:
                subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(__file__).with_name('body_path_worker.py')),'--','--spec',case['spec_path'],'--output',str(geometry)],stdout=log,stderr=subprocess.STDOUT,check=True)
            publish(checkpoint,evaluate(geometry,case,spec))
        result=json.loads(checkpoint.read_bytes()); assert result==evaluate(geometry,case,spec); results[case['name']]=result
        print(case['name'],result['decision'],'actor overlaps',len(result.get('actor_overlap_ticks',[])),'scenery',len(result.get('scenery_overlap_rows',[])),flush=True)
    publish(RESULT,dict(bindings=b,cases=results,decision='await_independent_gait_review' if all(r['decision']=='await_independent_gait_review' for r in results.values()) else 'reject_body_paths'))


if __name__=='__main__': main()
