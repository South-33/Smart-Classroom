"""Frozen, render-free contact feasibility gate on the original retreat."""
import json
import math
from pathlib import Path
import subprocess

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT=Path(__file__).parent/'output/v1'
FREEZE=P/'benchmark/receipts/contact-stepping-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def summarize(payload,count):
    rows=payload['rows']
    if [r['tick'] for r in rows]!=list(range(count)) or any(v<=0 for v in payload['sole_counts'].values()):
        raise ValueError('incomplete contact evidence')
    feet=[f for r in rows for f in r['feet'].values()]
    planted=[f for f in feet if f['target']['stance']]
    slip=[f['planted_step_m'] for f in planted if f['planted_step_m'] is not None]
    metrics=dict(ticks=count,step_bounds=payload['bounds'],sole_counts=payload['sole_counts'],
        max_root_error_m=max(r['root_error_m'] for r in rows),
        max_reach_error_m=max(f['reach_error_m'] for f in feet),
        max_pelvis_drop_m=max(r['pelvis_drop_m'] for r in rows),
        max_pelvis_step_m=max(abs(a['pelvis_drop_m']-b['pelvis_drop_m']) for a,b in zip(rows,rows[1:])),
        min_mesh_z_m=min(r['ground_min_z_m'] for r in rows),
        max_planted_lowest_z_m=max(f['sole_z_range_m'][0] for f in planted),
        max_planted_step_m=max(slip),planted_comparisons=len(slip),
        max_knee_flexion_deg=max(f['knee_flexion_deg'] for f in feet),
        min_ankle_separation_m=min(math.dist(r['feet']['l']['ankle'],r['feet']['r']['ankle']) for r in rows),
        unsupported_ticks=sum(not any(f['target']['stance'] for f in r['feet'].values()) for r in rows))
    if any(not math.isfinite(v) for v in metrics.values() if isinstance(v,(int,float))):
        raise ValueError('nonfinite summary')
    checks=dict(root=metrics['max_root_error_m']<=1e-4,reach=metrics['max_reach_error_m']<=.005,
        ground=metrics['min_mesh_z_m']>=-.01,contact=metrics['max_planted_lowest_z_m']<=.01,
        slip=metrics['max_planted_step_m']<=.015,pelvis=metrics['max_pelvis_drop_m']<=.12 and metrics['max_pelvis_step_m']<=.05,
        knee=metrics['max_knee_flexion_deg']<=100,separation=metrics['min_ankle_separation_m']>=.08,
        support=metrics['unsupported_ticks']==0)
    return dict(metrics=metrics,checks=checks,passed=all(checks.values()))


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    spec=read_bound(Path(f['spec_path']),f['spec_sha256']); count=len(spec['actors'][1]['trajectory']['samples'])
    original=read_bound(Path(f['original_manifest_path']),f['original_manifest_sha256'])
    OUT.mkdir(parents=True,exist_ok=True); folder=OUT/'geometry'
    with (OUT/'blender.log').open('wb') as log:
        subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1',
            '--python',str(Path(__file__).with_name('geometry_worker.py')),'--','--renderer',str(Path(__file__).with_name('renderer_trial.py')),
            '--spec',f['spec_path'],'--output',str(folder)],stdout=log,stderr=subprocess.STDOUT,check=True)
    manifest=json.loads((folder/'render-manifest.json').read_bytes()); raw=folder/'contacts.json'
    summary=summarize(json.loads(raw.read_bytes()),count)
    assert len(manifest['samples'])==len(original['samples'])==count
    for a,b in zip(manifest['samples'],original['samples'],strict=True):
        assert {k:v for k,v in a.items() if k!='actors'}=={k:v for k,v in b.items() if k!='actors'}
        for ar,br in zip(a['actors'],b['actors'],strict=True):
            assert {k:v for k,v in ar.items() if k!='root_m'}=={k:v for k,v in br.items() if k!='root_m'}
            assert math.dist(ar['root_m'][:2],br['root_m'][:2])<=1e-4
    publish(RESULT,dict(bindings=f['bindings'],summary=summary,contact_sha256=sha256_file(raw),
        manifest_sha256=sha256_file(folder/'render-manifest.json'),decision='await_independent_contact_gait_review' if summary['passed'] else 'reject_contact_geometry'))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
