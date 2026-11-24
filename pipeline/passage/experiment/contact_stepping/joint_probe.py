"""Freeze and check simultaneous contact replay before installed-camera pixels."""
import json
from pathlib import Path
import subprocess

from pipeline.passage.experiment.contact_stepping.contact_gate import summarize
from pipeline.passage.experiment.contact_stepping.triplet_probe import finite, validate_manifest
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/joint-v1'
FREEZE=P/'benchmark/receipts/contact-triplet-joint-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def boundary_diagnostics(rows,expected,count,roles):
    actor_ids=list(expected)
    assert finite(rows) and [(r['tick'],r['camera_index']) for r in rows]==[(t,c) for t in range(count) for c in range(roles)]
    assert all(set(r['actors'])==set(actor_ids) for r in rows)
    assert all(isinstance(r['actor_surface_overlap_pairs'],int) and r['actor_surface_overlap_pairs']>=0 if r['camera_index']==0 else r['actor_surface_overlap_pairs'] is None for r in rows)
    assert all([r['tick'] for r in data]==list(range(count)) for data in expected.values())
    differences=[]
    for row in rows:
        tick=row['tick']; changed=[]
        for name in actor_ids:
            actual=row['actors'][name]; reference=expected[name][tick]
            same=actual['mesh_sha256']==reference['mesh_sha256']
            assert actual['matches_inspection']==same
            if not same or actual['vertex_count']!=reference['vertex_count']: changed.append(name)
        if changed: differences.append(dict(tick=tick,camera_index=row['camera_index'],actors=changed))
    overlaps=[dict(tick=r['tick'],pairs=r['actor_surface_overlap_pairs']) for r in rows if r['actor_surface_overlap_pairs']]
    return differences,overlaps


def evaluate(folder,case,spec):
    count=len(spec['actors'][0]['trajectory']['samples']); roles=len(spec['cameras'])
    actor_ids=[a['actor_id'] for a in spec['actors']]
    boundary_file=folder/'boundaries.json'; rows=json.loads(boundary_file.read_bytes())
    expected={}
    for name in actor_ids:
        b=spec['renderer']['contact_schedules'][name]['inspection_geometry']; data=read_bound(Path(b['path']),b['sha256'])
        assert data['actor']==name
        expected[name]=data['rows']
    differences,overlaps=boundary_diagnostics(rows,expected,count,roles)
    original=read_bound(Path(case['manifest_path']),case['manifest_sha256'])
    manifest=folder/'render-manifest.json'; actual=json.loads(manifest.read_bytes()); validate_manifest(actual,original)
    contacts={}
    for name in actor_ids:
        path=folder/f'contacts-{name}.json'; payload=json.loads(path.read_bytes()); assert finite(payload)
        contacts[name]=dict(sha256=h(path),exact=h(path)==case['contact_sha256'][name],summary=summarize(payload,count))
    passed=not differences and not overlaps and all(c['exact'] and c['summary']['passed'] for c in contacts.values())
    return dict(spec_sha256=case['spec_sha256'],manifest_sha256=h(manifest),boundary_sha256=h(boundary_file),camera_boundaries=len(rows),
        actor_mesh_comparisons=len(rows)*len(actor_ids),contacts=contacts,mesh_differences=differences,surface_overlap_ticks=overlaps,
        decision='joint_geometry_qualified' if passed else 'reject_joint_geometry')


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if h(Path(__file__))!=b['helper_sha256']: raise ValueError('helper drift')
    for path,digest in b['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    results={}
    for case in f['cases']:
        folder=OUT/case['name']; geometry=folder/'geometry'; spec=read_bound(Path(case['spec_path']),case['spec_sha256']); checkpoint=folder/'result.json'
        if not checkpoint.exists():
            with (folder/'blender.log').open('xb') as log:
                subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1',
                    '--python',str(Path(__file__).with_name('joint_replay.py')),'--','--spec',case['spec_path'],'--output',str(geometry)],stdout=log,stderr=subprocess.STDOUT,check=True)
            publish(checkpoint,evaluate(geometry,case,spec))
        result=json.loads(checkpoint.read_bytes()); assert result==evaluate(geometry,case,spec)
        results[case['name']]=result
        print(case['name'],result['decision'],'mesh differences',len(result['mesh_differences']),'surface overlap ticks',len(result['surface_overlap_ticks']),flush=True)
    publish(RESULT,dict(bindings=b,cases=results,decision='joint_geometry_qualified' if all(r['decision']=='joint_geometry_qualified' for r in results.values()) else 'reject_joint_geometry'))


if __name__=='__main__': main()
