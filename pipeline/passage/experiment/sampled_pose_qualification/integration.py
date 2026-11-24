"""Qualify the corrected renderer at both camera boundaries on frozen sources."""
import json
from pathlib import Path
import subprocess

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.pose_qualification import summarize
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent / 'output/integration-v1'
FREEZE = P / 'benchmark/receipts/sampled-pose-integration-v1-freeze-20261125.json'
RESULT = OUT / 'v1.json'


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f = json.loads(FREEZE.read_bytes())
    b = f['bindings']
    if sha256_file(Path(__file__)) != b['helper_sha256']:
        raise ValueError('helper drift')
    for name, digest in b['files'].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError(f'input drift: {name}')
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for row in f['cases']:
        name = row['name']
        spec = read_bound(Path(row['spec_path']), row['spec_sha256'])
        raw = OUT / (name + '.json')
        if raw.exists():
            raise FileExistsError(raw)
        with (OUT / (name+'.log')).open('wb') as log:
            subprocess.run([str(discover_blender()), '--background', '--factory-startup', '--python-exit-code','1',
                '--python',str(Path(__file__).with_name('integration_worker.py')),'--',
                '--renderer',str(P/'training/rendered_observation_blender.py'), '--reference',f['reference_path'],
                '--spec',row['spec_path'],'--result',str(raw)],stdout=log,stderr=subprocess.STDOUT,check=True)
        payload = json.loads(raw.read_bytes())
        if payload['camera_calls'] != 178:
            raise ValueError('incomplete paired-camera boundaries')
        result = summarize(payload['rows'],[a['actor_id'] for a in spec['actors']],range(89),{0,1,39,47,49,50,60,88})
        results[name]=dict(**result,raw_sha256=sha256_file(raw),camera_calls=payload['camera_calls'],blender=payload['blender'])
        print(name,results[name],flush=True)
    publish(RESULT,dict(bindings=b,summary=results,decision='integrated_pose_qualified' if all(r['passed'] for r in results.values()) else 'integrated_pose_rejected'))


if __name__=='__main__':
    main()
