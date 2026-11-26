"""Privileged separation of detected pixels, without restoring missed pixels.

Separate instance capacity from observable association. Keep the previous
contamination-aware geometry, motion calibration and side-free solver fixed.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import pack, unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    admission_pixel_capacity as pixels, correlated_transfer as transfer,
    ground_region_capacity as region, joint_episode_association as joint,
    local_link_evidence as local, path_continuity as pc,
    relative_ground_motion as relative, side_free_runs as runs,
    surface_height_capacity as height, trimmed_height_geometry as trimmed,
    visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def split_frame(detected, owned):
    """Intersect a detector union with each disjoint visible actor mask."""
    if not owned:
        return []
    shape = owned[0].shape
    union = pixels.union(detected, shape)
    seen = np.zeros(shape, bool)
    result = []
    for mask in owned:
        if mask.shape != shape or np.any(mask & seen):
            raise ValueError('owned masks overlap or differ in shape')
        seen |= mask
        result.append(union & mask)
    return result


def split_data(data, exact_data, exact_credit):
    if data['rows'] != exact_data['rows'] or tuple(data['shape']) != tuple(exact_data['shape']):
        raise ValueError('visible data clock differs')
    shape = tuple(data['shape'])
    frames = []
    for k in range(len(data['rows'])):
        lo, hi = map(int, data['offsets'][k:k+2])
        a, b = map(int, exact_data['offsets'][k:k+2])
        detected = [unpack(data['masks'][i], shape) for i in range(lo, hi)]
        owned = [unpack(exact_data['masks'][i], shape) for i in range(a, b)]
        split = split_frame(detected, owned)
        frames.append([(pack(m), v.tight_box(m), 1., exact_credit[i])
                       for i, m in zip(range(a, b), split, strict=True) if m.any()])
    return v.make_data(data, frames)


def slot(row, credit):
    return row['camera_role'], row['frame_index'], credit[0]


def prepare(data, credits, rows, spec, hits, radius, baseline, dt):
    shape = tuple(data['shape'])
    cal = {r: relative.basis(c, shape) for r, c in spec['cameras'].items()}
    exact, side = joint.state_measurements(rows, credits, spec['actors'], range(len(rows)))
    records, bounds, ids = [], [], []
    seen = set()
    for i, row in enumerate(rows):
        key = slot(row, credits[i])
        mask = unpack(data['masks'][i], shape).ravel()
        n = int(mask.sum())
        p, z = hits[key]
        keep = mask[p]
        p, z = p[keep], z[keep]
        b = trimmed.support(p, z, shape, cal[key[0]], radius, n)
        poly = region.region(b) if b is not None else np.empty((0, 2))
        covered = bool(len(poly) and np.all(exact[i] @ region.NORMALS.T <= b + 1e-8))
        state = ('inside' if poly[:, 1].min() > 0 else 'outside' if poly[:, 1].max() < 0 else None) if len(poly) else None
        # The current solver cannot use two simultaneous views of the same
        # root. Retain its earlier privileged coincident-root admission rule.
        tick_root = (row['frame_index'], *map(float, exact[i]))
        eligible = bool(len(poly))
        duplicate = eligible and tick_root in seen
        if eligible and not duplicate:
            ids.append(i)
            seen.add(tick_root)
        bounds.append(b.tolist() if b is not None else [0.] * len(region.NORMALS))
        records.append(dict(row=i, slot=key, pixels=n, hits=len(p), canonical=key in baseline,
                            supported=b is not None, nonempty=eligible, covered=covered,
                            definite=state is not None, wrong_side=state is not None and state != side[i],
                            cross_view_duplicate=duplicate))
    retained = {slot(rows[i], credits[i]) for i in ids}
    census = dict(rows=len(rows), canonical=len(baseline), canonical_retained=len(retained & baseline),
                  admitted=len(ids), supported=sum(r['supported'] for r in records),
                  nonempty=sum(r['nonempty'] for r in records), covered=sum(r['covered'] for r in records),
                  new_covered=sum(r['covered'] and not r['canonical'] for r in records),
                  definite=sum(r['definite'] for r in records), wrong_side=sum(r['wrong_side'] for r in records),
                  cross_view_duplicate=sum(r['cross_view_duplicate'] for r in records))
    geometry_ok = census['canonical_retained'] == census['canonical'] and census['covered'] == census['nonempty'] and not census['wrong_side']
    groups = relative.runs(ids, rows, credits, [None] * len(rows), dt)
    e = dict(rows=rows, credits=credits, dt=dt, bounds=bounds, side=side,
             exact={str(i): exact[i].tolist() for i in ids}, groups=groups)
    return e, records, census, geometry_ok


def run(path):
    f = json.loads(path.read_bytes())
    digest = sha256_file(path)
    files = f['bindings']['files']
    if sha256_file(Path(__file__)) != f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p, h in files.items():
        if sha256_file(Path(p)) != h:
            raise ValueError('binding differs: ' + p)

    def load(p):
        return json.loads(Path(p).read_bytes())

    def bound(p, h):
        if files[p] != h:
            raise ValueError('case binding differs: ' + p)
        return load(p)

    audit = load(f['admission_raw'])
    prior = load(f['corroborated_raw'])
    acq = load(f['evidence_raw'])
    material = load(f['material_map_raw'])
    trained = load(f['calibration_raw'])
    if (audit['decision'] != 'distinct_actor_capacity_requires_optional_or_split_resources' or
            not prior['gate'] or not trained['gate'] or trained['coupled'] or trained['mode'] != 'flow_region_depth'):
        raise ValueError('control differs')
    co = v.NativeMaskCohort(Path(f['cohort']), files[f['cohort']])
    if any(files.get(k) != h for k, h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    scenes = {s.key: s for s in co.scenes}
    specs = {tuple(c['key']): c['spec_path'] for c in load(f['cohort'])['rows']}
    evidence = {tuple(c['key']): c for c in acq['cases']}
    workers = {tuple(c['key']): c['worker_files'] for c in material['cases']}
    pixel_cases = {tuple(c['key']): c for c in audit['cases']}
    if len(prior['cases']) != 6 or set(evidence) != set(pixel_cases) or set(evidence) != {tuple(c['key']) for c in prior['cases']}:
        raise ValueError('scope differs')
    out = Path(f['result_path']).parent
    cases = []
    decode_open = True
    cv2.setNumThreads(1)
    radius = np.asarray(f['radius'])
    for c in prior['cases']:
        key = tuple(c['key'])
        a, p = evidence[key], pixel_cases[key]
        old = bound(a['evidence_path'], a['evidence_sha256'])
        px = bound(p['source'], p['sha256'])
        if not transfer.passes(c['score'], key[1]) or any(tuple(x['key']) != key for x in (old, px)):
            raise ValueError('scene control differs')
        checkpoint = out / ('-'.join(key) + '.json')
        if checkpoint.exists():
            x = load(checkpoint)
            if x['freeze_sha256'] != digest or tuple(x['key']) != key:
                raise ValueError('checkpoint differs')
        else:
            s = scenes[key]
            data = co.observations(s)
            credit = co.audit(s, data)
            if old['rows'] != v.observation_index(data, s.source.fps) or old['credits'] != credit['credits'] or old['observation_binding'] != data['binding']:
                raise ValueError('observations differ')
            variants, _ = v.variants(s, data, credit)
            exact_data, exact_credit = variants['visible_exact']
            split, credits = split_data(data, exact_data, exact_credit)
            rows = v.observation_index(split, s.source.fps)
            if any(files.get(k) != h for k, h in a['worker_files'].items()):
                raise ValueError('worker differs')
            meta = Path(next(k for k in a['worker_files'] if k.endswith('/result.json')))
            prev = next(k for k in workers[key] if k.endswith('/result.json'))
            hits = height.read_hits(meta.parent, load(meta), exact_data, exact_credit, bound(prev, workers[key][prev]))
            spec = load(specs[key])
            baseline = {slot(old['rows'][i], old['credits'][i]) for i in map(int, old['exact'])}
            expected = {(r['role'], r['tick'], r['actor']): r['all'] for r in px['actors'] if r['all']}
            actual = {slot(r, credits[i]): int(unpack(split['masks'][i], tuple(split['shape'])).sum())
                      for i, r in enumerate(rows)}
            if actual != expected:
                raise ValueError('split-union pixel census differs')
            e, records, census, geometry_ok = prepare(split, credits, rows, spec, hits, radius, baseline, old['dt'])
            e.update(key=key, truth=old['truth'])
            count = 0
            for _ in pc.path_candidates(e['groups'], rows, e['dt']):
                count += 1
                if count > 500:
                    break
            result = dict(score=dict(scored=False, reason='geometry_or_work_limit'))
            if not decode_open:
                result = dict(score=dict(scored=False, reason='earlier_gate_failure'))
            elif geometry_ok and count <= 500 and len(e['groups']) <= 12:
                edges = {(i, j): (rows[j]['frame_index'] - rows[i]['frame_index']) * e['dt']
                         for i, j in sorted(runs.edges(e['groups']))}
                measured, n = local.measure(s, split, e, spec['cameras'], edges)
                pairs = [dict(edge=r['edge'], exact=(np.asarray(e['exact'][str(r['edge'][1])]) -
                         e['exact'][str(r['edge'][0])]).tolist(), values={'flow_region_depth': r['value']}) for r in measured]
                result = dict(runs.evaluate(e, pairs, trained['scale'], trained['calibration']),
                              frame_pairs=n, pairs=measured)
            x = dict(freeze_sha256=digest, key=key, records=records, census=census,
                     geometry_ok=geometry_ok, groups=e['groups'], candidate_paths=count, **result)
            publish(checkpoint, x)
        decode_open = decode_open and x['geometry_ok'] and transfer.passes(x['score'], key[1])
        cases.append(dict(key=key, census=x['census'], geometry_ok=x['geometry_ok'],
                          runs=len(x['groups']), candidate_paths=x['candidate_paths'],
                          score=x['score'], control_score=c['score'], source=checkpoint.as_posix(), sha256=sha256_file(checkpoint)))
        print(key, x['census'], 'runs', len(x['groups']), 'paths', x['candidate_paths'], x['score'], flush=True)
    summary = {k: sum(c['census'][k] for c in cases) for k in cases[0]['census']}
    scored = [c['score'] for c in cases if c['score']['scored']]
    scores = {k: {n: sum(s[k][n] for s in scored) for n in ('tp', 'fp', 'fn')}
              for k in ('actor_interval125', 'midpoint500')}
    gate = len(cases) == 6 and decode_open
    publish(Path(f['result_path']), dict(freeze_sha256=digest, bindings=f['bindings'], cases=cases,
            summary=summary, scores=scores, gate=gate,
            decision='split_union_capacity_qualified' if gate else 'split_union_capacity_not_qualified'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', type=Path, required=True)
    run(p.parse_args().freeze)
