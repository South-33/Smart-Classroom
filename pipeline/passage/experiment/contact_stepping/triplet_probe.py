"""Qualify unchanged reach-aware contact planning on distinct triplet motions."""
import json
import math
from pathlib import Path
import subprocess

from pipeline.passage.experiment.contact_stepping.contact_gate import summarize
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent / 'output/triplet-v1'
FREEZE = P / 'benchmark/receipts/contact-triplet-v1-freeze-20261125.json'
RESULT = OUT / 'v1.json'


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


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f = json.loads(FREEZE.read_bytes())
    b = f['bindings']
    if sha256_file(Path(__file__)) != b['helper_sha256']:
        raise ValueError('helper drift')
    for path, digest in b['files'].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f'input drift: {path}')
    results = {}
    for case in f['cases']:
        name = case['name']; folder = OUT/name
        spec = read_bound(Path(case['spec_path']), case['spec_sha256'])
        original = read_bound(Path(case['manifest_path']), case['manifest_sha256'])
        target = next(a for a in spec['actors'] if a['actor_id'] == case['actor'])
        assert spec['renderer']['contact_actor'] == case['actor']
        count = len(target['trajectory']['samples'])
        checkpoint = folder/'result.json'
        if checkpoint.exists():
            result = json.loads(checkpoint.read_bytes())
            assert result['spec_sha256'] == case['spec_sha256']
        else:
            geometry = folder/'geometry'
            with (folder/'blender.log').open('xb') as log:
                subprocess.run([str(discover_blender()), '--background', '--factory-startup', '--python-exit-code','1',
                    '--python',str(Path(__file__).with_name('reach_worker.py')),'--','--renderer',str(Path(__file__).with_name('reach_trial.py')),
                    '--spec',case['spec_path'],'--output',str(geometry)],stdout=log,stderr=subprocess.STDOUT,check=True)
            schedule = geometry/'schedule.json'; neutral = geometry/'neutral_geometry.json'; payload = json.loads(schedule.read_bytes())
            assert finite(payload) and finite(json.loads(neutral.read_bytes()))
            manifest = geometry/'render-manifest.json' if payload['schedule'] is not None else geometry/'neutral/render-manifest.json'
            validate_manifest(json.loads(manifest.read_bytes()), original)
            result = dict(spec_sha256=case['spec_sha256'],actor=case['actor'],search=payload['diagnostic'],
                schedule_sha256=sha256_file(schedule),neutral_sha256=sha256_file(neutral),manifest_sha256=sha256_file(manifest),
                decision='no_schedule_found_in_bounded_search')
            if payload['schedule'] is not None:
                contacts = geometry/'contacts.json'; rows = json.loads(contacts.read_bytes())
                assert finite(rows)
                summary = summarize(rows,count)
                result.update(summary=summary,contact_sha256=sha256_file(contacts),decision='geometry_qualified' if summary['passed'] else 'reject_contact_geometry')
            if case.get('expected_contact_sha256'):
                assert result['contact_sha256']==case['expected_contact_sha256'], 'representative replay differs'
                assert result['schedule_sha256']==case['expected_schedule_sha256'], 'representative schedule differs'
            publish(checkpoint,result)
        # Revalidate retained results rather than trust a completion marker.
        geometry = folder/'geometry'; q=json.loads((geometry/'schedule.json').read_bytes())
        assert sha256_file(geometry/'schedule.json')==result['schedule_sha256']
        assert sha256_file(geometry/'neutral_geometry.json')==result['neutral_sha256']
        manifest=geometry/'render-manifest.json' if q['schedule'] is not None else geometry/'neutral/render-manifest.json'
        assert sha256_file(manifest)==result['manifest_sha256']
        validate_manifest(json.loads(manifest.read_bytes()),original)
        if q['schedule'] is not None:
            contacts=geometry/'contacts.json'; assert sha256_file(contacts)==result['contact_sha256']
            rows=json.loads(contacts.read_bytes()); assert finite(rows) and summarize(rows,count)==result['summary']
        results[name]=result
        print(name,result,flush=True)
    publish(RESULT,dict(bindings=b,cases=results,decision='await_triplet_visual_review' if all(r['decision']=='geometry_qualified' for r in results.values()) else 'reject_triplet_geometry'))


if __name__=='__main__': main()
