"""Shared mask geometry and historical ideal-grouped scene preparation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.passage.benchmark.mask_audit_evidence import evidence
from pipeline.passage.benchmark.mask_observations import read_cache, source_rows
from pipeline.passage.benchmark.mask_state_rows import observation_rows
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import read_bound
from pipeline.passage.training.source_binding import sha256_file

ROLES = ('inside', 'outside')


def ray(camera, u, v, aspect):
    f = np.asarray(camera['forward'], dtype=float)
    f /= np.linalg.norm(f)
    right = np.cross(f, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    scale = np.tan(np.deg2rad(camera['hfov_deg']) / 2)
    d = f + scale * ((2*u-1)*right + (1-2*v)*aspect*up)
    return d / np.linalg.norm(d)


def mask_row(row, camera, shape):
    x = row['features'].numpy()
    u, v, w, h = map(float, x[:4])
    left, right, top, bottom = u-w/2, u+w/2, v-h/2, v+h/2
    # Camera rays normalize changes in yaw, tilt and FOV. The clipping flags
    # explicitly distinguish image-edge truncation from a true body endpoint.
    rays = np.concatenate([ray(camera, u, a, shape[0]/shape[1]) for a in (top, v, bottom)] +
                          [ray(camera, a, v, shape[0]/shape[1]) for a in (left, right)])
    clip = (left <= .5/shape[1], right >= 1-.5/shape[1],
            top <= .5/shape[0], bottom >= 1-.5/shape[0])
    return np.concatenate(([1.], x, [row['confidence']], rays, clip)).astype(np.float32)


def build_scene(row, acquired, bindings):
    spec = read_bound(Path(row['spec_path']), row['spec_sha256'])
    folder = Path(spec['output_dir'])
    path = Path(acquired['observation_path'])
    source = acquired['source']['source_sha256']
    credit, _, cache = evidence(folder, source, path, acquired['observation_sha256'], acquired['model_sha256'])
    frames, _ = source_rows(folder, source)
    with np.load(path, allow_pickle=False) as f:
        provenance = json.loads(str(f['binding'].item()))
    if provenance['producer_sha256'] != bindings['dependencies']['pipeline/passage/benchmark/mask_observations.py']:
        raise ValueError('observation producer drift')
    data = read_cache(path, provenance, frames)
    manifest = json.loads((folder / 'render-manifest.json').read_bytes())
    actors = [a['actor_id'] for a in manifest['actors']]
    times = np.array([s['timestamp_ms'] for s in manifest['samples']])
    if not np.array_equal(times, np.arange(89)*125.):
        raise ValueError('native source clock differs')
    x = np.zeros((len(actors), len(times), 2, 39), np.float32)
    rank = {}
    for obs, (actor, share) in zip(observation_rows(data), credit['credits'], strict=True):
        if actor is None or share < .5:
            continue
        index = (actors.index(actor), obs['source_frame'], ROLES.index(obs['role']))
        quality = (share, obs['confidence'])
        if index in rank and rank[index] >= quality:
            continue
        rank[index] = quality
        x[index] = mask_row(obs, spec['cameras'][obs['role']], data['shape'])
    # Only labels use physical roots. Actor identity is used solely for the
    # privileged grouping and scoring; it is not a learned feature.
    y = np.array([[s['actors'][i]['root_m'][1] for s in manifest['samples']] for i in range(len(actors))], np.float32)
    if any(not a['actor_present'] for s in manifest['samples'] for a in s['actors']):
        raise ValueError('unexpected absent actor in diagnostic')
    return dict(group=row['group'], arm=row['arm'], actors=actors, x=x, y=y,
                events=row['events'], cache_sha256=sha256_file(cache), fold=int(row['group'].rsplit('-', 1)[1]) % 4)
