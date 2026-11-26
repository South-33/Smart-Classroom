"""Measure the pixel capacity lost by privileged canonical admission.

Compare the full detector union with the previously admitted subset. Actor
pixels and the canonical subset are diagnostic oracles, never input features.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


def union(masks, shape):
    return np.logical_or.reduce(masks, axis=0) if len(masks) else np.zeros(shape, bool)


def frame_capacity(masks, admitted, actor_masks, represented):
    """One camera/tick, including empty detector frames and mixed masks."""
    if len(admitted) != len(masks):
        raise ValueError('admission extent differs')
    shape = masks.shape[1:]
    selected = union(masks[admitted], shape)
    all_pixels = union(masks, shape)
    actors = {}
    occupancy = np.zeros(shape, bool)
    for actor, mask in actor_masks.items():
        if mask.shape != shape or not mask.any() or np.any(occupancy & mask):
            raise ValueError('visible actor masks differ')
        occupancy |= mask
        actors[actor] = dict(visible=int(mask.sum()), canonical=int((mask & selected).sum()),
                             all=int((mask & all_pixels).sum()), represented=actor in represented)
    omitted = []
    for i in np.flatnonzero(~admitted):
        mask = masks[i]
        new = mask & ~selected
        others = np.delete(masks, i, axis=0)
        # Exact containment is only a union-preserving upper bound. A
        # pure mask contained in a mixed mask can still carry instance value.
        contained = any(not np.any(mask & ~other) for other in others)
        added = {actor: int((new & target).sum()) for actor, target in actor_masks.items()}
        omitted.append(dict(index=int(i), pixels=int(mask.sum()),
                            new_pixels=int(new.sum()), new_human_pixels=int((new & occupancy).sum()),
                            exclusive_pixels=int((mask & ~union(others, shape)).sum()),
                            contained_by_other=contained, added={a: n for a, n in added.items() if n}))
    return actors, omitted


def summarize(actors, omitted):
    stats = Counter()
    for a in actors:
        stats['visible_slots'] += 1
        stats['represented_slots'] += a['represented']
        stats['all_half'] += 2 * a['all'] >= a['visible']
        stats['canonical_half'] += 2 * a['canonical'] >= a['visible']
        gain = a['all'] - a['canonical']
        stats['slots_gaining_pixels'] += gain > 0
        stats['new_actor_pixels'] += gain
        if not a['represented']:
            stats['unrepresented_slots_gaining_pixels'] += gain > 0
            stats['unrepresented_new_pixels'] += gain
        stats['half_coverage_recovered'] += 2 * a['canonical'] < a['visible'] <= 2 * a['all']
        stats['unrepresented_half_coverage_recovered'] += (not a['represented'] and
            2 * a['canonical'] < a['visible'] <= 2 * a['all'])
    groups = {}
    for kind in ('low_credit', 'same_view_duplicate', 'cross_view_duplicate'):
        values = [r for r in omitted if r['kind'] == kind]
        groups[kind] = dict(rows=len(values), contained=sum(r['contained_by_other'] for r in values),
            no_new_human_pixels=sum(not r['new_human_pixels'] for r in values),
            new_human_pixels=sum(r['new_human_pixels'] for r in values),
            multiple_new_actors=sum(len(r['added']) > 1 for r in values),
            adds_unrepresented_actor=sum(r['adds_unrepresented_actor'] for r in values))
    return dict(slots=dict(stats), groups=groups)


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

    prior = load(f['corroborated_raw'])
    broad = load(f['trimmed_raw'])
    acq = load(f['evidence_raw'])
    if not prior['gate'] or not broad['geometry_gate'] or broad['gate']:
        raise ValueError('control differs')
    co = v.NativeMaskCohort(Path(f['cohort']), files[f['cohort']])
    if any(files.get(k) != h for k, h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    scenes = {s.key: s for s in co.scenes}
    evidence = {tuple(c['key']): c for c in acq['cases']}
    trimmed = {tuple(c['key']): c for c in broad['cases']}
    if len(prior['cases']) != 6 or set(evidence) != set(trimmed) or set(evidence) != {tuple(c['key']) for c in prior['cases']}:
        raise ValueError('scope differs')
    out = Path(f['result_path']).parent
    cases = []
    cv2.setNumThreads(1)
    for c in prior['cases']:
        key = tuple(c['key'])
        a, b = evidence[key], trimmed[key]
        e = bound(a['evidence_path'], a['evidence_sha256'])
        t = bound(b['source'], b['sha256'])
        if tuple(e['key']) != key or tuple(t['key']) != key:
            raise ValueError('scene differs')
        checkpoint = out / ('-'.join(key) + '.json')
        if checkpoint.exists():
            x = load(checkpoint)
            if x['freeze_sha256'] != digest or tuple(x['key']) != key:
                raise ValueError('checkpoint differs')
        else:
            s = scenes[key]
            data = co.observations(s)
            truth = co.audit(s, data)
            if e['rows'] != v.observation_index(data, s.source.fps) or e['credits'] != truth['credits'] or e['observation_binding'] != data['binding']:
                raise ValueError('observations differ')
            ids = set(map(int, e['exact']))
            if ids != {r['row'] for r in t['records'] if r['audit_kind'] == 'admitted'}:
                raise ValueError('admission differs')
            manifest = load(s.source.folder / 'render-manifest.json')
            visible = defaultdict(list)
            for row, shown in zip(manifest['actor_masks'], truth['visible'], strict=True):
                if shown:
                    visible[row['role'], row['source_frame']].append(row)
            shape = tuple(data['shape'])
            actors, omitted = [], []
            for k, frame in enumerate(data['rows']):
                lo, hi = map(int, data['offsets'][k:k+2])
                masks = np.asarray([unpack(data['masks'][i], shape) for i in range(lo, hi)]).reshape(-1, *shape)
                admitted = np.asarray([i in ids for i in range(lo, hi)], bool)
                represented = {e['credits'][i][0] for i in range(lo, hi) if i in ids}
                owned = {}
                for row in visible[frame['role'], frame['source_frame']]:
                    m = cv2.imread(str(s.source.folder / row['path']), cv2.IMREAD_GRAYSCALE)
                    if m is None or m.shape != shape or np.any((m != 0) & (m != 255)) or row['actor_id'] in owned:
                        raise ValueError('visible mask differs')
                    owned[row['actor_id']] = m > 0
                aa, oo = frame_capacity(masks, admitted, owned, represented)
                actors.extend(dict(actor=a, role=frame['role'], tick=frame['source_frame'], **v) for a, v in aa.items())
                for r in oo:
                    i = lo + r.pop('index')
                    r.update(row=i, kind=t['records'][i]['audit_kind'],
                             adds_unrepresented_actor=any(a not in represented for a in r['added']))
                    omitted.append(r)
            if len(omitted) + len(ids) != len(e['rows']):
                raise ValueError('row extent differs')
            x = dict(freeze_sha256=digest, key=key, actors=actors, omitted=omitted,
                     summary=summarize(actors, omitted))
            publish(checkpoint, x)
        cases.append(dict(key=key, summary=x['summary'], source=checkpoint.as_posix(), sha256=sha256_file(checkpoint)))
        print(key, x['summary'], flush=True)
    slots = Counter()
    for c in cases:
        slots.update(c['summary']['slots'])
    groups = {k: {n: sum(c['summary']['groups'][k][n] for c in cases)
                  for n in cases[0]['summary']['groups'][k]} for k in cases[0]['summary']['groups']}
    if sum(g['rows'] for g in groups.values()) != 52:
        raise ValueError('omitted row count differs')
    decision = ('distinct_actor_capacity_requires_optional_or_split_resources'
                if slots['unrepresented_half_coverage_recovered'] else
                'no_material_unrepresented_actor_recovery')
    publish(Path(f['result_path']), dict(freeze_sha256=digest, bindings=f['bindings'], cases=cases,
            summary=dict(slots=dict(slots), groups=groups), decision=decision))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', type=Path, required=True)
    run(p.parse_args().freeze)
