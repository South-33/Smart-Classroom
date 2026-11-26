"""Separate broad candidate retention from unsupported local commitment."""
import argparse
import json
from pathlib import Path

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_transfer as transfer, hybrid_local_runs as hybrid,
    local_link_evidence as local, path_continuity as pc,
    side_free_runs as runs, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def corroborate(records, tight):
    # First choose on the entire broad graph. Removing an unsupported
    # winner must not promote a farther slot or another competitor.
    selected = set(hybrid.links(records))
    kept = [r for r in records if tuple(r['edge']) in selected and
            (r['value'] is not None or tuple(r['edge']) in tight)]
    return kept, sorted(selected - {tuple(r['edge']) for r in kept})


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

    broad = load(f['trimmed_raw'])
    tight = load(f['anonymous_raw'])
    acq = load(f['evidence_raw'])
    trained = load(f['calibration_raw'])
    if not broad['geometry_gate'] or broad['gate'] or tight['geometry_gate'] or not trained['gate'] or trained['coupled'] or trained['mode'] != 'flow_region_depth':
        raise ValueError('control differs')
    co = v.NativeMaskCohort(Path(f['cohort']), files[f['cohort']])
    if any(files.get(k) != h for k, h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    scenes = {s.key: s for s in co.scenes}
    specs = {tuple(c['key']): c['spec_path'] for c in load(f['cohort'])['rows']}
    evidence = {tuple(c['key']): c for c in acq['cases']}
    direct = {tuple(c['key']): c for c in tight['cases']}
    if len(broad['cases']) != 6 or set(evidence) != set(direct) or set(evidence) != {tuple(c['key']) for c in broad['cases']}:
        raise ValueError('scope differs')
    cv2.setNumThreads(1)
    out = Path(f['result_path']).parent
    cases = []
    for c in broad['cases']:
        key = tuple(c['key'])
        a, d = evidence[key], direct[key]
        e = bound(a['evidence_path'], a['evidence_sha256'])
        b = bound(c['source'], c['sha256'])
        t = bound(d['source'], d['sha256'])
        if any(tuple(x['key']) != key for x in (e, b, t)):
            raise ValueError('scene differs')
        checkpoint = out / ('-'.join(key) + '.json')
        if checkpoint.exists():
            x = load(checkpoint)
            if x['freeze_sha256'] != digest or tuple(x['key']) != key:
                raise ValueError('checkpoint differs')
        else:
            ids = sorted(map(int, e['exact']))
            bounds = [r['bounds'] if r['bounds'] is not None else e['bounds'][i]
                      for i, r in enumerate(b['records'])]
            tight_ids = [i for i in ids if t['records'][i]['nonempty']]
            tight_bounds = [r['bounds'] for r in t['records']]
            _, possible = local.candidates(ids, e['rows'], bounds, e['dt'])
            _, corroborated = local.candidates(tight_ids, e['rows'], tight_bounds, e['dt'])
            changed = dict(e, bounds=bounds)
            reused = b['decoded'] is not None
            if reused:
                records = b['decoded']['records']
                n = b['decoded']['frame_pairs']
                if {tuple(r['edge']): r['gap_ms'] for r in records} != possible:
                    raise ValueError('cached candidate extent differs')
            else:
                s = scenes[key]
                data = co.observations(s)
                if e['rows'] != v.observation_index(data, s.source.fps) or e['observation_binding'] != data['binding']:
                    raise ValueError('observation differs')
                records, n = local.measure(s, data, changed, load(specs[key])['cameras'], possible)
            kept, rejected = corroborate(records, corroborated)
            changed, pairs, audit = hybrid.prepare(changed, kept)
            count = 0
            for _ in pc.path_candidates(changed['groups'], e['rows'], e['dt']):
                count += 1
                if count > 500:
                    break
            result = dict(score=dict(scored=False, reason='mixed_or_excessive_fragments'))
            if not audit['mixed_runs'] and count <= 500 and audit['runs'] <= 12:
                result = runs.evaluate(changed, pairs, trained['scale'], trained['calibration'])
            x = dict(freeze_sha256=digest, key=key, audit=audit, rejected=rejected,
                     candidate_paths=count, groups=changed['groups'], records=records,
                     reused=reused, frame_pairs=n, **result)
            publish(checkpoint, x)
        cases.append(dict(key=key, audit=x['audit'], rejected=x['rejected'],
                          candidate_paths=x['candidate_paths'], reused=x['reused'],
                          score=x['score'], source=checkpoint.as_posix(), sha256=sha256_file(checkpoint)))
        print(key, x['audit'], 'rejected', x['rejected'], 'paths', x['candidate_paths'], x['score'], flush=True)
        if not transfer.passes(x['score'], key[1]):
            break
    scored = [c['score'] for c in cases if c['score']['scored']]
    scores = {k: {n: sum(s[k][n] for s in scored) for n in ('tp', 'fp', 'fn')}
              for k in ('actor_interval125', 'midpoint500')}
    summary = {k: sum(c['audit'][k] for c in cases) for k in cases[0]['audit']}
    gate = len(cases) == 6 and all(transfer.passes(c['score'], c['key'][1]) for c in cases)
    publish(Path(f['result_path']), dict(freeze_sha256=digest, bindings=f['bindings'],
            cases=cases, scores=scores, summary=summary, gate=gate,
            decision='corroborated_local_runs_qualified' if gate else 'corroborated_local_runs_not_qualified'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', type=Path, required=True)
    run(p.parse_args().freeze)
