"""Consumed-training diagnostic: local evidence and exact-label capacity.

No model fit. Context features use only observable candidate geometry; selected
chains are a separate, potentially contaminated diagnostic history.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import local_pair_evidence, local_pair_model, spatial_continuation


def velocity(scene):
    """Image-center and log-scale rates per native tick, not absolute lanes."""
    a, b = scene.features[:, :18], scene.features[:, 18:36]
    gap = np.maximum(scene.pairs[:, 2], 1)[:, None]
    return np.c_[(b[:, :2] - a[:, :2]),
                 np.log(np.maximum(b[:, [2, 3, 5]], 1e-8) / np.maximum(a[:, [2, 3, 5]], 1e-8))] / gap


def context(scene):
    """Best preceding/following velocity agreement over raw candidates.

    Separately record the selected-chain history (may itself be incorrect).
    Missing support is explicit, never a zero residual. No audit labels enter.
    """
    v = velocity(scene)
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for r, (i, j, gap) in enumerate(scene.pairs.tolist()):
        if gap:
            incoming[j].append(r)
            outgoing[i].append(r)
    result = {}
    for r, (i, j, gap) in enumerate(scene.pairs.tolist()):
        if not gap:
            continue
        values = {'motion': float(np.linalg.norm(scene.features[r, 36:38]) / gap),
                  'scale': float(np.linalg.norm(v[r, 2:])),
                  'overlap_loss': float(1 - scene.features[r, 39]),
                  'height': float(max(scene.features[r, 3], scene.features[r, 21])),
                  'competition': [len(outgoing[i]), len(incoming[j])],
                  'same_tick': [int(sum(scene.pairs[k, 2] == 0 for k in scene.incident[i])),
                                int(sum(scene.pairs[k, 2] == 0 for k in scene.incident[j]))]}
        for name, rows, height in [('before', incoming[i], scene.features[r, 3]),
                                   ('after', outgoing[j], scene.features[r, 21])]:
            values[name + '_count'] = len(rows)
            for kind, candidates in [('raw', rows), ('selected', [k for k in rows if k in scene.selected])]:
                if not candidates:
                    values[name + '_' + kind] = None
                    continue
                delta = v[candidates] - v[r]
                delta[:, :2] /= max(float(height), 1e-8)
                # Equal weight to the center-rate and log-scale-rate blocks.
                cost = np.sqrt(np.mean(delta[:, :2] ** 2, axis=1) + np.mean(delta[:, 2:] ** 2, axis=1))
                values[name + '_' + kind] = float(cost.min())
        for kind in ('raw', 'selected'):
            supported = [values[n + '_' + kind] for n in ('before', 'after') if values[n + '_' + kind] is not None]
            values[kind + '_residual'] = float(np.mean(supported)) if supported else None
            values[kind + '_support'] = len(supported)
        result[r] = values
    return result


METRICS = ('motion', 'scale', 'overlap_loss', 'raw_residual', 'selected_residual')


def compare(wrong, correct):
    """Lower is better; do not rank residuals with unequal support counts."""
    result = {}
    for m in METRICS:
        a, b = wrong[m], correct[m]
        if a is None or b is None or (m.endswith('_residual') and wrong[m.replace('residual', 'support')] != correct[m.replace('residual', 'support')]):
            result[m] = 'unavailable'
        else:
            result[m] = 'correct' if b < a - 1e-8 else 'wrong' if a < b - 1e-8 else 'tie'
    return result


def audit(scene, values):
    """Match same-scene, same-gap selected controls by density and scale."""
    correct = sorted(r for r in scene.selected if scene.labels[r] == 1)
    rows = []
    for r in scene.incorrect():
        i, j, gap = scene.pairs[r].tolist()
        w = values[r]
        def rank(k):
            c = values[k]
            return (sum(abs(a-b) for a,b in zip(w['competition']+w['same_tick'], c['competition']+c['same_tick'], strict=True)),
                    abs(np.log(max(w['height'], 1e-8) / max(c['height'], 1e-8))), k)
        control = min((k for k in correct if scene.pairs[k, 2] == gap), key=rank, default=None)
        out, inc = scene.correct_alternatives(r)
        alternatives = sorted({scene.by_edge[i, k] for k in out} | {scene.by_edge[k, j] for k in inc})
        rows.append(dict(edge=[i,j], gap=gap, features=w,
                         control=None if control is None else dict(edge=scene.pairs[control,:2].tolist(), features=values[control], comparison=compare(w, values[control])),
                         alternatives=[dict(edge=scene.pairs[k,:2].tolist(), gap=int(scene.pairs[k,2]), features=values[k], comparison=compare(w, values[k])) for k in alternatives],
                         correct_candidate_including_dropped=int(sum(scene.labels[k]==1 and scene.pairs[k,2]>0 and (scene.pairs[k,0]==i or scene.pairs[k,1]==j) for k in scene.neighborhood(r)))))
    return rows


def exact_retained(scene):
    """Privileged intervention: repair temporal links, hold duplicate decisions."""
    kept = sorted(scene.retained)
    remap = {i:k for k,i in enumerate(kept)}
    costs = {(remap[i], remap[j]): 0.5 for (i,j,g),y in zip(scene.pairs.tolist(),scene.labels,strict=True)
             if g and y == 1 and i in remap and j in remap}
    chosen = spatial_continuation.assign([None]*len(kept),costs)
    after = dict(chosen); incoming = {j for _,j in chosen}
    groups = []
    for i in range(len(kept)):
        if i in incoming:
            continue
        chain = [i]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        groups.append([kept[k] for k in chain])
    if sorted(i for g in groups for i in g) != kept:
        raise ValueError('oracle coverage differs')
    return groups


def summarize(cases):
    out = {}
    for scope in ('focus','counterflow','all'):
        cs = [c for c in cases if scope=='all' or (c['key'][1]=='counterflow')==(scope=='counterflow')]
        rows = [r for c in cs for r in c['errors']]
        result = dict(errors=len(rows), alternatives=sum(bool(r['alternatives']) for r in rows),
                      no_correct_candidate_even_with_drops=sum(r['correct_candidate_including_dropped']==0 for r in rows),
                      matched_controls=sum(r['control'] is not None for r in rows),
                      raw_support=dict(Counter(str(r['features']['raw_support']) for r in rows)),
                      selected_support=dict(Counter(str(r['features']['selected_support']) for r in rows)),
                      oracle_retained={k:sum(c['oracle_retained'][k] for c in cs) for k in ('tp','fp','fn')},
                      correct_links_before=sum(c['correct_links_before'] for c in cs),
                      correct_links_after=sum(c['correct_links_after'] for c in cs))
        result['matched_ranking'] = {m:dict(Counter(r['control']['comparison'][m] for r in rows if r['control'] is not None)) for m in METRICS}
        result['alternative_ranking'] = {m:dict(Counter('correct' if any(a['comparison'][m]=='correct' for a in r['alternatives']) else 'wrong' if any(a['comparison'][m]=='wrong' for a in r['alternatives']) else 'tie' if any(a['comparison'][m]=='tie' for a in r['alternatives']) else 'unavailable' for r in rows if r['alternatives'])) for m in METRICS}
        out[scope] = result
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', type=Path, required=True)
    args = p.parse_args()
    freeze = json.loads(args.freeze.read_bytes())
    bound = local_pair_evidence.bound_bytes
    bound(Path(__file__), freeze['bindings']['helper_sha256'])
    for path, sha in freeze['bindings']['files'].items():
        bound(Path(path), sha)
    def load(key):
        return json.loads(bound(Path(freeze[key]), freeze['bindings']['files'][freeze[key]]))
    plan = {(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    old = {tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    cases = []
    for scene in local_pair_evidence.load_evidence(Path(freeze['pair_receipt'])):
        row = plan[scene.key]
        spec = json.loads(bound(Path(row['spec_path']),row['spec_sha256']))
        roots = {a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        obs = old[scene.key]['observations']
        oracle = exact_retained(scene)
        score = local_pair_model.score_groups(oracle,obs,roots,row['events'])['results']['root_joint']['score']
        cases.append(dict(key=scene.key, errors=audit(scene,context(scene)) if scene.incorrect() else [],
                          oracle_retained=score, correct_links_before=int(sum(scene.labels[r]==1 for r in scene.selected)),
                          correct_links_after=sum(len(g)-1 for g in oracle)))
    if len(cases)!=104 or sum(len(c['errors']) for c in cases)!=73:
        raise ValueError('frozen audit scope differs')
    output = Path(freeze['result_path'])
    if output.exists():
        raise FileExistsError(output)
    result = dict(freeze_sha256=hashlib.sha256(args.freeze.read_bytes()).hexdigest(), summary=summarize(cases), cases=cases)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result['summary'],indent=2))


if __name__ == '__main__':
    main()
