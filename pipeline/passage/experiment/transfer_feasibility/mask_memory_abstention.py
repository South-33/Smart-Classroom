"""Consumed synthetic diagnostic: learn to abstain from high-IoU false links.

Held-family calibration of the observer's presence readout. Assignment,
candidate scope, duplicate decisions and the original IoU rank are fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility import (
    local_pair_evidence, local_pair_model, mask_memory_scope, mask_memory_settlement,
)


ARMS = {'overlap': (0,), 'overlap_geometry': (0, 1), 'presence': (0, 1, 2, 3)}
RIDGE = .1


def features(row, prompts, logit):
    i, j = row['edge']
    a, b = map(float, row['presence'])
    pa, pb = float(prompts[str(i)]['presence']), float(prompts[str(j)]['presence'])
    if min(a, b, pa, pb) < 0 or max(a, b, pa, pb) > 1:
        raise ValueError('presence outside native normalized range')
    # Zero anchor confidence cannot support positive retention evidence.
    retention = min(a / pa if pa > 0 else 0., b / pb if pb > 0 else 0.)
    x = np.array([row['score'], logit, min(a, b), retention], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite observation feature')
    return x


def family_weights(y, families):
    """Equal class mass and equal family mass within each class."""
    y, families = np.asarray(y), np.asarray(families)
    if set(y.tolist()) != {0, 1}:
        raise ValueError('both known classes required')
    w = np.zeros(len(y), dtype=np.float64)
    for cls in (0, 1):
        groups = sorted(set(families[y == cls].tolist()))
        for g in groups:
            mask = (y == cls) & (families == g)
            w[mask] = .5 / (len(groups) * int(mask.sum()))
    return w


def fit(x, y, families):
    """Deterministic convex balanced BCE + L2; no hyperparameter search."""
    w = family_weights(y, families)
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean)**2, axis=0, weights=w)).clip(1e-6)
    z = torch.from_numpy((x - mean) / scale)
    target = torch.from_numpy(y.astype(np.float64))
    weights = torch.from_numpy(w)
    coef = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    intercept = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coef, intercept], max_iter=100, tolerance_grad=1e-9,
                                  tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def objective():
        optimizer.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z @ coef + intercept, target,
                 reduction='none') * weights).sum() + .5 * RIDGE * (coef @ coef)
        loss.backward()
        return loss

    optimizer.step(objective)
    loss = float(objective().detach())
    grad = float(torch.cat((coef.grad, intercept.grad.reshape(1))).abs().max())
    if not np.isfinite(loss) or grad > 1e-5:
        raise ValueError(f'linear fit did not converge: {loss}, gradient {grad}')
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.detach().numpy().tolist(),
                intercept=float(intercept.detach()), loss=loss, max_gradient=grad)


def predict(model, x):
    return (x - model['mean']) / model['scale'] @ np.asarray(model['coef']) + model['intercept']


def selected_score(scene, obs, roots, events, groups):
    return local_pair_model.score_groups(groups, obs, roots, events)['results']['root_joint']['score']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    args = parser.parse_args()
    raw = args.freeze.read_bytes(); f = json.loads(raw); bound = local_pair_evidence.bound_bytes
    for path, sha in f['bindings']['files'].items():
        bound(Path(path), sha)

    def load(k):
        return json.loads(bound(Path(f[k]), f['bindings']['files'][f[k]]))

    old = {tuple(c['binding']['key']): c for c in load('anonymous')['cases']}
    plan = {(r['group'], r['arm']): r for r in load('plan')['rows'] if r['split'] == 'train'}
    held = load('held_result'); held_cases = {tuple(c['key']): c for c in held['cases']}
    prior = load('settlement_result'); cases = {tuple(c['key']): c for c in prior['cases']}
    if prior['decision'] != 'gate_failed' or len(cases) != 26 or set(cases) != set(held_cases) or not set(cases) <= set(plan):
        raise ValueError('frozen scene scope differs')
    for path, sha in prior['checkpoint_hashes'].items():
        bound(Path(path), sha)
    torch.set_num_threads(2)
    scenes = {}; eligible = []
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key = scene.key
        if key not in cases:
            continue
        c = cases[key]; h = held_cases[key]; obs = old[key]['observations']
        bound(Path(h['logits_path']), h['logits_sha256'])
        with np.load(h['logits_path'], allow_pickle=False) as z:
            if str(z['freeze'].item()) != held['freeze_sha256'] or not np.array_equal(z['pairs'], scene.pairs[scene.pairs[:,2]>0]):
                raise ValueError('pair logit binding differs')
            logits = dict(zip(map(tuple, z['pairs'][:,:2].tolist()), map(float, z['pair']), strict=True))
            baseline = local_pair_model.fixed_duplicate_partition(scene, obs, z['pair'])
        fixed, scope = mask_memory_scope.open_slots(mask_memory_scope.temporal_edges(scene), mask_memory_scope.selected_edges(baseline))
        if fixed != set(map(tuple,c['fixed'])) or scope != {tuple(r['edge']) for r in c['rows']}:
            raise ValueError('observable scope differs')
        spec = json.loads(bound(Path(plan[key]['spec_path']), plan[key]['spec_sha256']))
        roots = {a['actor_id']: [s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        groups, chosen = mask_memory_settlement.assign(scene, fixed, scope, c['rows'])
        if chosen != set(map(tuple,c['selected'])) or selected_score(scene,obs,roots,plan[key]['events'],groups) != c['candidate']:
            raise ValueError('prior candidate replay differs')
        if selected_score(scene,obs,roots,plan[key]['events'],baseline) != c['baseline']:
            raise ValueError('baseline replay differs')
        scenes[key] = (scene, fixed, scope, obs, roots)
        for row in c['rows']:
            if row['score'] <= .5:
                continue
            edge = tuple(row['edge']); label = int(scene.labels[scene.by_edge[edge]])
            eligible.append(dict(key=key, edge=edge, y=label, x=features(row,c['prompts'],logits[edge])))
    if (len(scenes), len(eligible), sum(r['y']==1 for r in eligible), sum(r['y']==0 for r in eligible)) != (26,465,453,12):
        raise ValueError('eligible census differs')
    x = np.stack([r['x'] for r in eligible]); y = np.asarray([r['y'] for r in eligible]); family = np.asarray([r['key'][0] for r in eligible])
    families = sorted({key[0] for key in scenes})
    models = {}; predictions = {arm: {} for arm in ARMS}
    for g in families:
        train = (family != g) & np.isin(y,[0,1]); test = family == g
        models[g] = {}
        for arm, columns in ARMS.items():
            view = x[:,columns]
            model = fit(view[train],y[train],family[train])
            models[g][arm] = dict(model, training_families=sorted(set(family[train].tolist())),
                                  train_true=int((y[train]==1).sum()), train_false=int((y[train]==0).sum()),
                                  held_pairs=int(test.sum()))
            for i, logit in zip(np.flatnonzero(test),predict(model,view[test]),strict=True):
                r = eligible[i]; predictions[arm][r['key'],r['edge']] = float(logit)
    results = []
    for key, (scene,fixed,scope,obs,roots) in scenes.items():
        c = cases[key]; arms = {}
        for arm in ARMS:
            pred = predictions[arm]
            filtered = [dict(r,score=r['score'] if r['score']>.5 and pred[key,tuple(r['edge'])]>0 else 0.) for r in c['rows']]
            groups, chosen = mask_memory_settlement.assign(scene,fixed,scope,filtered)
            accepted = {tuple(r['edge']) for r in filtered if r['score']>.5}
            true = {e for e in scope if scene.labels[scene.by_edge[e]]==1}
            arms[arm] = dict(score=selected_score(scene,obs,roots,plan[key]['events'],groups),
                             eligible_true=len(accepted & true), eligible_wrong=len(accepted-true),
                             selected_wrong=len(chosen-true), selected=sorted(chosen),
                             logits=[dict(edge=r['edge'],logit=pred[key,tuple(r['edge'])]) for r in c['rows'] if r['score']>.5])
        results.append(dict(key=key,baseline=c['baseline'],prior=c['candidate'],exact=c['eligible_true_only'],arms=arms))
    summary = {}
    for part in ('focus','counterflow','all'):
        cs = [c for c in results if part=='all' or (c['key'][1]=='counterflow')==(part=='counterflow')]
        summary[part] = {mode:{k:sum(c[mode][k] for c in cs) for k in ('tp','fp','fn','correct_links','wrong_links')}
                         for mode in ('baseline','prior','exact')}
        for arm in ARMS:
            s = {k:sum(c['arms'][arm]['score'][k] for c in cs) for k in ('tp','fp','fn','correct_links','wrong_links')}
            s.update({k:sum(c['arms'][arm][k] for c in cs) for k in ('eligible_true','eligible_wrong','selected_wrong')})
            summary[part][arm] = s
    checks = {arm:dict(focus=summary['focus'][arm]['tp']>=23 and summary['focus'][arm]['fp']==0,
                        counterflow=summary['counterflow'][arm]['tp']>=13 and summary['counterflow'][arm]['fp']==0)
              for arm in ARMS}
    payload = dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],
                   decision='presence_gate_passed' if all(checks['presence'].values()) else 'presence_gate_failed',
                   checks=checks,summary=summary,models=models,cases=results)
    out = Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(checks=checks,summary=summary),indent=2))


if __name__=='__main__':
    main()
