"""Validate physical manifests, finite evidence and simultaneous contact geometry."""
import json
import math
from pathlib import Path

from pipeline.passage.experiment.contact_stepping.contact_gate import summarize
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import read_bound
from pipeline.passage.training.source_binding import sha256_file as h


def validate_manifest(actual, original):
    if actual['actors'] != original['actors']:
        raise ValueError('actor provenance changed')
    for a, b in zip(actual['samples'], original['samples'], strict=True):
        if {k:v for k,v in a.items() if k!='actors'} != {k:v for k,v in b.items() if k!='actors'}:
            raise ValueError('clock changed')
        for ar, br in zip(a['actors'], b['actors'], strict=True):
            if {k:v for k,v in ar.items() if k!='root_m'} != {k:v for k,v in br.items() if k!='root_m'}:
                raise ValueError('actor phase or trajectory changed')
            if math.dist(ar['root_m'][:2], br['root_m'][:2]) > 1e-4:
                raise ValueError('physical root changed')


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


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
