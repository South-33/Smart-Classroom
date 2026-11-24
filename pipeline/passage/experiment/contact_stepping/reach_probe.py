"""Frozen reach-aware support feasibility trial; no images or model fitting."""
import json
import math
from pathlib import Path
import subprocess

from pipeline.passage.experiment.contact_stepping.probe import summarize
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT=Path(__file__).parent/'output/reach-v2'
FREEZE=P/'benchmark/receipts/contact-stepping-v2-freeze-20261125.json'
RESULT=OUT/'v2.json'


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']: raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if sha256_file(Path(name))!=digest: raise ValueError(f'input drift: {name}')
    spec=read_bound(Path(f['spec_path']),f['spec_sha256']); count=len(spec['actors'][1]['trajectory']['samples']); original=read_bound(Path(f['original_manifest_path']),f['original_manifest_sha256'])
    OUT.mkdir(parents=True,exist_ok=True); folder=OUT/'geometry'
    with (OUT/'blender.log').open('wb') as log:
        subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(__file__).with_name('reach_worker.py')),'--','--renderer',str(Path(__file__).with_name('reach_trial.py')),'--spec',f['spec_path'],'--output',str(folder)],stdout=log,stderr=subprocess.STDOUT,check=True)
    schedule=folder/'schedule.json'; q=json.loads(schedule.read_bytes()); neutral=folder/'neutral_geometry.json'
    manifest=folder/'render-manifest.json' if q['schedule'] is not None else folder/'neutral/render-manifest.json'; m=json.loads(manifest.read_bytes())
    assert len(m['samples'])==len(original['samples'])==count
    for a,z in zip(m['samples'],original['samples'],strict=True):
        assert {k:v for k,v in a.items() if k!='actors'}=={k:v for k,v in z.items() if k!='actors'}
        for ar,zr in zip(a['actors'],z['actors'],strict=True):
            assert {k:v for k,v in ar.items() if k!='root_m'}=={k:v for k,v in zr.items() if k!='root_m'}
            assert math.dist(ar['root_m'][:2],zr['root_m'][:2])<=1e-4
    result=dict(bindings=b,schedule_sha256=sha256_file(schedule),neutral_sha256=sha256_file(neutral),manifest_sha256=sha256_file(manifest),search=q['diagnostic'])
    if q['schedule'] is None:
        result['decision']='no_schedule_found_in_bounded_search'
    else:
        contacts=folder/'contacts.json'; summary=summarize(json.loads(contacts.read_bytes()),count)
        result.update(summary=summary,contact_sha256=sha256_file(contacts),decision='await_independent_contact_gait_review' if summary['passed'] else 'reject_contact_geometry')
    publish(RESULT,result); print(json.dumps({k:v for k,v in result.items() if k!='bindings'},indent=2),flush=True)


if __name__=='__main__': main()
