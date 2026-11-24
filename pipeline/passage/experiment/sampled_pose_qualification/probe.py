"""Qualify independent sampled poses on the remaining frozen training controls."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.pose_qualification import summarize
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent / 'output'
FREEZE = P / 'benchmark/receipts/sampled-pose-qualification-v1-freeze-20261125.json'
RESULT = OUT / 'v1.json'
MESH_TICKS = {0, 1, 39, 47, 49, 50, 60, 88}


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_bytes())
    bindings = freeze['bindings']
    if sha256_file(Path(__file__)) != bindings['helper_sha256']:
        raise ValueError('helper drift')
    for name, digest in bindings['files'].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError(f'input drift: {name}')
    blender = discover_blender()
    worker = P / 'training/pose_qualification_blender.py'
    renderer = P / 'training/rendered_observation_blender.py'
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for row in freeze['cases']:
        name, spec_path = row['name'], Path(row['spec_path'])
        spec = read_bound(spec_path, row['spec_sha256'])
        actors = [a['actor_id'] for a in spec['actors']]
        if not actors or len(set(actors)) != len(actors) or any(len(a['trajectory']['samples']) != 89 for a in spec['actors']):
            raise ValueError(f'invalid 89-tick source: {name}')
        raw = OUT / (name + '.json')
        if raw.exists():
            raise FileExistsError(raw)
        with (OUT / (name + '.log')).open('wb') as log:
            subprocess.run([str(blender), '--background', '--factory-startup', '--python-exit-code', '1',
                            '--python', str(worker), '--', '--renderer', str(renderer), '--spec', str(spec_path),
                            '--result', str(raw), '--mechanisms', 'sampled_basis'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        payload = json.loads(raw.read_bytes())
        if set(payload['rows']) != {'sampled_basis'}:
            raise ValueError('unexpected mechanism')
        result = summarize(payload['rows']['sampled_basis'], actors, range(89), MESH_TICKS)
        results[name] = dict(**result, raw_sha256=sha256_file(raw), blender=payload['blender'], timings=payload['timings'])
        print(name, results[name], flush=True)
    publish(RESULT, dict(bindings=bindings, summary=results,
                         decision='sampled_pose_qualified' if all(x['passed'] for x in results.values()) else 'sampled_pose_rejected'))


if __name__ == '__main__':
    main()
