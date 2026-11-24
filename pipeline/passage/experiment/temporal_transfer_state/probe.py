"""Training-only oracle association diagnostic of signed physical transfer state."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.mask_audit_evidence import evidence
from pipeline.passage.benchmark.mask_observations import read_cache, source_rows
from pipeline.passage.benchmark.mask_state_rows import observation_rows
from pipeline.passage.experiment.joint_diverse_curriculum import compare, compact_control
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import read_bound, publish, P
from pipeline.passage.training.source_binding import sha256_file

OUT = P / 'experiment/temporal_transfer_state/output'
FREEZE = P / 'benchmark/receipts/temporal-transfer-oracle-v1-freeze-20261125.json'
RESULT = OUT / 'v1.json'
TAPS = (-4, -2, 0, 2, 4)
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


def features(scene, temporal):
    x = scene['x']
    taps = TAPS if temporal else (0,)
    # Zero padding is absence, not a repeated edge observation. Do not use
    # clip time, actor name, ground-truth geometry or root coordinates.
    pad = np.pad(x, ((0, 0), (4, 4), (0, 0), (0, 0)))
    parts = [pad[:, 4+t:4+t+x.shape[1]] for t in taps]
    valid = np.logical_or.reduce([a[..., 0].any(axis=2) for a in parts])
    return np.concatenate(parts, axis=2).reshape(x.shape[:2]+(-1,)), valid


def decode(values, valid):
    result = []
    previous = None
    for i in np.flatnonzero(valid):
        v = float(values[i])
        if previous is not None:
            j, u = previous
            if (u >= 0) != (v >= 0):
                t = 125*(j+(i-j)*abs(u)/(abs(u)+abs(v)))
                result.append(('entry' if v >= 0 else 'exit', t))
        previous = i, v
    return result


def role_events(x):
    visible = x[..., 0].astype(bool)
    values = np.where(visible[:, 0], 1., -1.)
    return decode(values, visible.sum(1) == 1)


def fit(train, temporal):
    parts = [(features(s, temporal), s['y']) for s in train]
    x = torch.from_numpy(np.concatenate([f[v] for (f, v), _ in parts]))
    y = torch.from_numpy(np.concatenate([np.clip(y[v], -1., 1.) for (_, v), y in parts]))
    mean, std = x.mean(0), x.std(0).clamp_min(.02)
    x = (x-mean)/std
    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    # Fixed training recipe; emphasize near-plane error without discarding
    # stationary observations or selecting epochs using held-out scores.
    for _ in range(40):
        for ids in torch.randperm(len(x)).split(512):
            pred = model(x[ids]).squeeze(-1)
            target = y[ids]
            loss = (((pred-target)**2)*(1+3*(1-target.abs()))).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval(), mean, std


def score(scene, predictions, method):
    rows = []
    for name, events in zip(scene['actors'], predictions, strict=True):
        truth = [(e['direction'], e['timestamp_ms']) for e in scene['events'] if e['actor_id'] == name]
        tp = sum(compact_control.match([t for d, t in truth if d == k], [t for d, t in events if d == k], -500, 500)
                 for k in ('entry', 'exit'))
        rows.append(dict(actor=name, truth=truth, predicted=events, tp=tp, fp=len(events)-tp, fn=len(truth)-tp))
    return dict(group=scene['group'], arm=scene['arm'], fold=scene['fold'], method=method, actors=rows)


def summarize(rows):
    return dict(**{k: sum(a[k] for r in rows for a in r['actors']) for k in ('tp', 'fp', 'fn')},
                exact_scenes=sum(all(a['fp']==a['fn']==0 for a in r['actors']) for r in rows),
                standalone_negative_fp=sum(a['fp'] for r in rows if r['arm']=='negative' for a in r['actors']),
                deciding_retreat_fp=sum(a['fp'] for r in rows if r['group']=='train-05' and r['arm']=='retreat'
                                         for a in r['actors'] if a['actor']=='second'))


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_bytes())
    for path, digest in freeze['bindings']['files'].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f'input binding drift: {path}')
    if sha256_file(Path(__file__)) != freeze['bindings']['helper_sha256']:
        raise ValueError('helper drift')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    z = json.loads(compare.FREEZE.read_bytes())
    receipt, plan, acquired = compare.bound_sources(z)
    rows = [r for r in plan['rows'] if r['split']=='train']
    if len(rows)!=104 or sum(len(r['events']) for r in rows)!=160:
        raise ValueError('training scope differs')
    scenes = []
    for i, row in enumerate(rows):
        scenes.append(build_scene(row, acquired[row['group'], row['arm']], receipt['bindings']))
        if (i+1)%8==0: print(f'loaded {i+1}/104', flush=True)
    results = {'role': [score(s, [role_events(x) for x in s['x']], 'role') for s in scenes]}
    for temporal in (False, True):
        key = 'temporal' if temporal else 'frame'
        results[key] = []
        for fold in range(4):
            model, mean, std = fit([s for s in scenes if s['fold']!=fold], temporal)
            for s in scenes:
                if s['fold']!=fold: continue
                x, valid = features(s, temporal)
                with torch.no_grad():
                    pred = model((torch.from_numpy(x)-mean)/std).squeeze(-1).numpy()
                results[key].append(score(s, [decode(v, m) for v, m in zip(pred, valid)], key))
            print(key, fold, summarize([r for r in results[key] if r['fold']==fold]), flush=True)
    summary = {k: summarize(v) for k,v in results.items()}
    a, b, c = (summary[k] for k in ('role', 'frame', 'temporal'))
    passed = c['tp']>=a['tp'] and c['fp']<a['fp'] and c['deciding_retreat_fp']==0 and c['standalone_negative_fp']==0 and c['fp']+c['fn']<b['fp']+b['fn']
    OUT.mkdir(parents=True, exist_ok=True)
    publish(RESULT, dict(bindings=freeze['bindings'], summary=summary, results=results,
                         audit_cache_sha256={s['group']+'/'+s['arm']:s['cache_sha256'] for s in scenes},
                         decision='qualify_return_motion_and_association' if passed else 'transfer_state_gate_failed'))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
