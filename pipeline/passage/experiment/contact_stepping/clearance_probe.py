"""Geometry-only comparison of the bounded upper-body correction."""
import json
import math
from pathlib import Path
import subprocess

from pipeline.passage.experiment.contact_stepping.arm_clearance import proximity
from pipeline.passage.experiment.contact_stepping.joint_gate import evaluate
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/arm-clearance-v1'
FREEZE=P/'benchmark/receipts/contact-arm-clearance-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def compare(rows,old_rows,spec):
    samples=[a['trajectory']['samples'] for a in spec['actors']]
    active=set(t for t,(a,b) in enumerate(zip(*samples,strict=True)) if a['actor_present'] and b['actor_present'] and proximity(math.dist(a['position_m'][:2],b['position_m'][:2]))>0)
    changed=set(); by_tick={}
    for a,b in zip(rows,old_rows,strict=True):
        t,c=a['tick'],a['camera_index']; assert (t,c)==(b['tick'],b['camera_index'])
        assert a['actors'].keys()==b['actors'].keys()
        meshes={name:r['mesh_sha256'] for name,r in a['actors'].items()}
        if c==0: by_tick[t]=meshes
        else: assert by_tick[t]==meshes,'camera boundary differs'
        for name,r in a['actors'].items():
            assert r['vertex_count']==b['actors'][name]['vertex_count']
            if r['mesh_sha256']!=b['actors'][name]['mesh_sha256']: changed.add(t)
    return dict(active_ticks=sorted(active),changed_ticks=sorted(changed),unexpected_changed_ticks=sorted(changed-active))


def main():
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']; assert not RESULT.exists() and h(Path(__file__))==b['helper_sha256']
    for p,digest in b['files'].items(): assert h(Path(p))==digest,p
    results={}
    for case in f['cases']:
        spec=read_bound(Path(case['spec_path']),case['spec_sha256']); folder=OUT/case['name']; geometry=folder/'geometry'
        with (folder/'blender.log').open('xb') as log:
            subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(__file__).with_name('arm_clearance.py')),'--','--spec',case['spec_path'],'--output',str(geometry)],stdout=log,stderr=subprocess.STDOUT,check=True)
        r=evaluate(geometry,case,spec)
        # evaluate compares to the OLD inspection mesh hashes. A difference is
        # expected only inside the proximity envelope; never bless these meshes
        # as new isolated inspection references without a separate review.
        d=compare(json.loads((geometry/'boundaries.json').read_bytes()),read_bound(Path(case['old_boundary_path']),case['old_boundary_sha256']),spec)
        passed=not r['surface_overlap_ticks'] and not d['unexpected_changed_ticks'] and bool(d['changed_ticks']) and all(c['exact'] and c['summary']['passed'] for c in r['contacts'].values())
        results[case['name']]=dict(geometry=r,envelope=d,passed=passed)
        print(case['name'],'geometry',passed,'overlaps',r['surface_overlap_ticks'],'changed',len(d['changed_ticks']), 'outside',d['unexpected_changed_ticks'],flush=True)
    publish(RESULT,dict(bindings=b,cases=results,decision='await_changed_motion_inspection' if all(r['passed'] for r in results.values()) else 'reject_arm_clearance'))


if __name__=='__main__': main()
