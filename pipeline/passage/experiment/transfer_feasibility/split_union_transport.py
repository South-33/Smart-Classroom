"""Isolate short-window pixel transport from the availability of pure seeds.

All seed owner associations are diagnostic oracles. No target owner pixels
enter the transport assignment; they are used only for its audit.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    admission_pixel_capacity as pixels, relative_ground_motion as relative,
    visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


ARMS = ('split_union', 'canonical_pure', 'canonical_raw')


def merge(old, new):
    """Zero is unsupported, -1 is conflicting, positives are seed labels."""
    return np.where((new == 0) | (old == new), old, np.where(old == 0, new, -1))


def label_map(shape, masks):
    out = np.zeros(shape, np.int16)
    for label, mask in masks:
        out = merge(out, np.where(mask, label, 0).astype(np.int16))
    return out


def target_metrics(label, truth, detected, assigned, possible, seeded):
    owned = truth == label
    chosen = assigned == label
    correct = int((owned & chosen).sum())
    total = int(chosen.sum())
    visible = int(owned.sum())
    possible_correct = int((owned & possible).sum())
    return dict(visible=visible, detected=int((owned & detected).sum()),
                assigned=total, correct=correct, wrong=total-correct,
                conflict=int((owned & (assigned == -1)).sum()),
                unsupported=int((owned & detected & (assigned == 0)).sum()),
                possible_correct=possible_correct, seeded=seeded,
                half_pure=2*correct >= visible and total > 0 and 5*correct >= 4*total,
                possible_half=2*possible_correct >= visible)


def decide_targets(rows):
    return {(r['role'], r['tick'], r['actor']) for r in rows
            if not r['represented'] and 2*r['canonical'] < r['visible'] <= 2*r['all']}


def evaluate(scene, data, exact_data, exact_credit, old, audit):
    shape = tuple(data['shape'])
    actors = {a: i+1 for i, a in enumerate(sorted({r['actor'] for r in audit['actors']}))}
    frames = {(r['role'], r['source_frame']): k for k, r in enumerate(data['rows'])}
    canonical = set(map(int, old['exact']))
    target = decide_targets(audit['actors'])
    truth_rows = {(r['role'], r['tick'], r['actor']): r for r in audit['actors']}
    targets = sorted({(role, tick) for role, tick, _ in target})
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    @lru_cache(maxsize=9)
    def image(k):
        x = cv2.imread(str(scene.source.folder / data['rows'][k]['path']), cv2.IMREAD_GRAYSCALE)
        if x is None or x.shape != shape:
            raise ValueError('source image differs')
        return x

    @lru_cache(maxsize=9)
    def frame(k):
        lo, hi = map(int, data['offsets'][k:k+2])
        a, b = map(int, exact_data['offsets'][k:k+2])
        owned = [(actors[exact_credit[i][0]], unpack(exact_data['masks'][i], shape)) for i in range(a, b)]
        truth = label_map(shape, owned)
        if np.any(truth == -1):
            raise ValueError('visible masks overlap')
        masks = [(i, unpack(data['masks'][i], shape)) for i in range(lo, hi)]
        detected = pixels.union([m for _, m in masks], shape)
        raw = [(actors[old['credits'][i][0]], m) for i, m in masks if i in canonical]
        return detected, truth, {
            'split_union': np.where(detected, truth, 0),
            'canonical_pure': label_map(shape, [(label, m & (truth == label)) for label, m in raw]),
            'canonical_raw': label_map(shape, raw),
        }

    records = []
    frame_pairs = 0
    for role, tick in targets:
        k = frames[role, tick]
        detected, truth, _ = frame(k)
        assignment = {a: np.zeros(shape, np.int16) for a in ARMS}
        possible = {a: np.zeros(shape, bool) for a in ARMS}
        seed_count = {a: Counter() for a in ARMS}
        for step in (-2, -1, 1, 2):
            j = frames.get((role, tick+step))
            if j is None:
                continue
            _, _, seed = frame(j)
            fw = dis.calc(image(k), image(j), None)
            bw = dis.calc(image(j), image(k), None)
            p, q = relative.flow_pairs(detected, np.ones(shape, bool), fw, bw)
            px, py = np.rint(p.T-.5).astype(np.intp)
            qx, qy = np.rint(q.T-.5).astype(np.intp)
            for a in ARMS:
                seed_count[a].update(int(x) for x in np.unique(seed[a]) if x > 0)
                votes = seed[a][qy, qx]
                assignment[a][py, px] = merge(assignment[a][py, px], votes)
                # Audit-only best correct neighbor bound, not a selector.
                possible[a][py, px] |= (votes > 0) & (votes == truth[py, px])
            frame_pairs += 1
        for actor, label in actors.items():
            slot = role, tick, actor
            r = truth_rows.get(slot)
            if r is None:
                continue
            results = {a: target_metrics(label, truth, detected, assignment[a], possible[a], seed_count[a][label])
                       for a in ARMS}
            if any(x['visible'] != r['visible'] or x['detected'] != r['all'] for x in results.values()):
                raise ValueError('target pixel census differs')
            records.append(dict(slot=slot, target=slot in target, represented=r['represented'], arms=results))
    if sum(r['target'] for r in records) != len(target):
        raise ValueError('target extent differs')
    return records, frame_pairs


def summarize(records):
    result = {}
    for name, selected in [('targets', [r for r in records if r['target']]),
                           ('represented', [r for r in records if r['represented']]),
                           ('all', records)]:
        result[name] = dict(slots=len(selected), arms={})
        for a in ARMS:
            rows = [r['arms'][a] for r in selected]
            result[name]['arms'][a] = {k: sum(r[k] for r in rows) for k in (
                'visible', 'detected', 'assigned', 'correct', 'wrong', 'conflict', 'unsupported',
                'possible_correct', 'half_pure', 'possible_half')}
            result[name]['arms'][a]['slots_seeded'] = sum(r['seeded'] > 0 for r in rows)
    return result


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

    prior = load(f['split_raw'])
    audit = load(f['admission_raw'])
    evidence = {tuple(c['key']): c for c in load(f['evidence_raw'])['cases']}
    pixel_cases = {tuple(c['key']): c for c in audit['cases']}
    if not prior['gate'] or len(prior['cases']) != 6 or set(evidence) != set(pixel_cases) or set(evidence) != {tuple(c['key']) for c in prior['cases']}:
        raise ValueError('control differs')
    co = v.NativeMaskCohort(Path(f['cohort']), files[f['cohort']])
    if any(files.get(k) != h for k, h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    scenes = {s.key: s for s in co.scenes}
    out = Path(f['result_path']).parent
    cases = []
    records = []
    cv2.setNumThreads(1)
    for c in prior['cases']:
        key = tuple(c['key'])
        a, p = evidence[key], pixel_cases[key]
        old = bound(a['evidence_path'], a['evidence_sha256'])
        px = bound(p['source'], p['sha256'])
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
            rr, n = evaluate(s, data, *variants['visible_exact'], old, px)
            x = dict(freeze_sha256=digest, key=key, records=rr, frame_pairs=n, summary=summarize(rr))
            publish(checkpoint, x)
        records.extend(x['records'])
        cases.append(dict(key=key, summary=x['summary'], frame_pairs=x['frame_pairs'],
                          source=checkpoint.as_posix(), sha256=sha256_file(checkpoint)))
        print(key, x['summary']['targets'], flush=True)
    summary = summarize(records)
    target = summary['targets']
    if target['slots'] != 56:
        raise ValueError('target census differs')
    ideal = target['arms']['split_union']
    raw = target['arms']['canonical_raw']
    decision = ('direct_transport_capacity_insufficient' if ideal['possible_half'] != 56 else
                'direct_consensus_insufficient' if ideal['half_pure'] != 56 else
                'seed_quality_or_availability_insufficient' if raw['half_pure'] != 56 else
                'direct_transport_control_qualified')
    publish(Path(f['result_path']), dict(freeze_sha256=digest, bindings=f['bindings'], cases=cases,
            summary=summary, decision=decision))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', type=Path, required=True)
    run(p.parse_args().freeze)
