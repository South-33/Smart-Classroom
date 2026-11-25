"""Consumed-training diagnostic: local evidence and exact-label capacity.

No model fit. Context features use only observable candidate geometry; selected
chains are a separate, potentially contaminated diagnostic history.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import spatial_continuation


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
