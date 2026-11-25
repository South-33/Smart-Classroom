"""Held-family temporal association with fixed duplicate decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility import local_context_audit, local_pair_evidence, local_pair_model


def raw_features(scene):
    """Append raw neighborhood evidence, never selected history or credit."""
    context = local_context_audit.context(scene)
    extra = np.zeros((len(scene.pairs),8), dtype=np.float32)
    for r, c in context.items():
        extra[r] = [c['before_raw'] or 0., c['after_raw'] or 0.,
                    *np.log1p([c['before_count'],c['after_count'],*c['competition'],*c['same_tick']])]
    return np.concatenate([scene.features,extra],axis=1)


def fixed_partition(scene, obs, temporal_logits):
    """Replay frozen duplicate clustering; replace only temporal scores."""
    temporal = scene.pairs[:,2]>0
    if len(temporal_logits)!=int(temporal.sum()):
        raise ValueError('temporal logit coverage')
    logits = np.empty(len(scene.pairs),np.float32)
    logits[temporal] = temporal_logits
    representative = dict(scene.duplicates)
    logits[~temporal] = [1. if representative.get(i,i)==representative.get(j,j) else -1.
                         for i,j,_ in scene.pairs[~temporal].tolist()]
    groups, dropped = local_pair_model.partition(obs,scene.pairs,logits,scene.area)
    if sorted(map(tuple,dropped))!=sorted(map(tuple,scene.duplicates)):
        raise ValueError(f'duplicate replay differs: {scene.key}')
    return groups


def edges(groups):
    return {(i,j) for g in groups for i,j in zip(g,g[1:])}


def publish(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8',newline='\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true',help='Prepare and bind context features without fitting or scoring')
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_bytes()); seal = digest(args.freeze)
    bound = local_pair_evidence.bound_bytes
    bound(Path(__file__),freeze['bindings']['helper_sha256'])
    for name, sha in freeze['bindings']['files'].items():
        bound(Path(name),sha)
    def load(key):
        return json.loads(bound(Path(freeze[key]),freeze['bindings']['files'][freeze[key]]))
    plan = {(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    old = {tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    audit = {tuple(c['key']):c for c in load('audit_result')['cases']}
    scenes = {s.key:s for s in local_pair_evidence.load_evidence(Path(freeze['pair_receipt']))}
    if len(scenes)!=104 or set(scenes)!=set(plan) or set(scenes)!=set(old) or set(scenes)!=set(audit):
        raise ValueError('frozen scope differs')
    torch.set_num_threads(2)
    out = Path(freeze['result_path']).parent; out.mkdir(parents=True,exist_ok=True)
    if Path(freeze['result_path']).exists():
        raise FileExistsError(freeze['result_path'])
    features = {}
    manifest_path = out/'feature-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_bytes())
        cache_hashes = {c['path']:c['sha256'] for c in manifest['files']}
        expected = {(out/('-'.join(key)+'-context.npz')).as_posix() for key in plan}
        if manifest['freeze_sha256']!=seal or set(cache_hashes)!=expected or len(manifest['files'])!=len(expected):
            raise ValueError('context cache manifest differs')
    elif not args.prepare:
        raise ValueError('prepare and bind context features before fitting')
    else:
        cache_hashes = None
    files = []
    for n,key in enumerate(plan,1):
        scene = scenes[key]; path = out/('-'.join(key)+'-context.npz')
        if cache_hashes is not None:
            bound(path,cache_hashes[path.as_posix()])
            with np.load(path,allow_pickle=False) as z:
                if str(z['freeze'].item())!=seal:
                    raise ValueError(f'context cache drift: {key}')
                x = z['x']
        else:
            x = raw_features(scene)
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream,x=x,freeze=seal)
            temp.replace(path)
        if x.shape!=(len(scene.pairs),50) or not np.array_equal(x[:,:42],scene.features) or not np.isfinite(x).all():
            raise ValueError(f'context feature coverage: {key}')
        features[key]=x
        files.append(dict(path=path.as_posix(),sha256=digest(path)))
        if n%26==0: print('prepared',n,flush=True)
    if args.prepare:
        if cache_hashes is None:
            publish(manifest_path,dict(freeze_sha256=seal,files=files))
        print('verified context feature manifest',digest(manifest_path),flush=True)
        return
    all_cases=[]; checkpoints=[]; decision='gate_passed'
    for fold in range(4):
        fold_path=out/f'fold-{fold}.json'
        train=[k for k in plan if int(k[0].rsplit('-',1)[1])%4!=fold]
        held=[k for k in plan if k not in train]
        if len(held)!=26 or {k[0] for k in train}&{k[0] for k in held}:
            raise ValueError('held-family split differs')
        if fold_path.exists():
            checkpoint=json.loads(fold_path.read_bytes())
            if checkpoint['freeze_sha256']!=seal or {tuple(c['key']) for c in checkpoint['cases']}!=set(held):
                raise ValueError('fold checkpoint drift')
            for c in checkpoint['cases']:
                bound(Path(c['logits_path']),c['logits_sha256'])
        else:
            arms={}
            for name,width in [('pair',42),('context',50)]:
                xs=[]; ys=[]
                for key in train:
                    s=scenes[key]; m=(s.pairs[:,2]>0)&(s.labels>=0)
                    xs.append(features[key][m,:width]); ys.append(s.labels[m])
                print('fit',fold,name,flush=True)
                arms[name]=local_pair_model.fit(np.concatenate(xs),np.concatenate(ys))
            cases=[]
            for key in held:
                s=scenes[key]; obs=old[key]['observations']; temporal=s.pairs[:,2]>0
                spec=json.loads(bound(Path(plan[key]['spec_path']),plan[key]['spec_sha256']))
                roots={a['actor_id']:[r['position_m'][:2] for r in a['trajectory']['samples']] for a in spec['actors']}
                logits={}; scores={}; counts={}; selections={}
                for name,width in [('pair',42),('context',50)]:
                    model,mean,std=arms[name]
                    with torch.no_grad():
                        logits[name]=model((torch.from_numpy(features[key][temporal,:width])-mean)/std).squeeze(-1).numpy()
                    groups=fixed_partition(s,obs,logits[name]); selected=edges(groups)
                    if name=='pair' and selected!=edges(s.groups):
                        raise ValueError(f'pair-only replay differs: {key}')
                    scores[name]=local_pair_model.score_groups(groups,obs,roots,plan[key]['events'])['results']['root_joint']['score']
                    counts[name]=dict(selected=len(selected),wrong=int(sum(s.labels[s.by_edge[e]]!=1 for e in selected)))
                    selections[name]=sorted(selected)
                path=out/('-'.join(key)+'-logits.npz'); temp=path.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    np.savez_compressed(stream,pairs=s.pairs[temporal],freeze=seal,**logits)
                temp.replace(path)
                cases.append(dict(key=key,fold=fold,scores=scores,counts=counts,selections=selections,
                                  exact_retained=audit[key]['oracle_retained'],logits_path=path.as_posix(),logits_sha256=digest(path)))
            checkpoint=dict(freeze_sha256=seal,cases=cases)
            publish(fold_path,checkpoint)
        all_cases.extend(checkpoint['cases']); checkpoints.append(dict(path=fold_path.as_posix(),sha256=digest(fold_path)))
        def sums(scope):
            cs=[c for c in all_cases if scope=='all' or (c['key'][1]=='counterflow')==(scope=='counterflow')]
            return dict(scenes=len(cs),**{a:{k:sum(c['scores'][a][k] for c in cs) for k in ('tp','fp','fn')} for a in ('pair','context')},
                        exact_retained={k:sum(c['exact_retained'][k] for c in cs) for k in ('tp','fp','fn')},
                        wrong_links={a:sum(c['counts'][a]['wrong'] for c in cs) for a in ('pair','context')})
        summary={scope:sums(scope) for scope in ('focus','counterflow','all')}
        print('fold',fold,json.dumps(summary),flush=True)
        if summary['focus']['context']['fp']>0 or summary['focus']['context']['fn']>2 or summary['counterflow']['context']['fp']>0 or summary['counterflow']['context']['fn']>28:
            decision='gate_failed_early'; break
    if decision=='gate_passed' and (len(all_cases)!=104 or summary['focus']['context']['tp']<94 or summary['counterflow']['context']['tp']<36):
        decision='gate_failed'
    publish(Path(freeze['result_path']),dict(freeze_sha256=seal,bindings=freeze['bindings'],decision=decision,summary=summary,cases=all_cases,fold_checkpoints=checkpoints,
                                            feature_manifest=dict(path=manifest_path.as_posix(),sha256=digest(manifest_path)),feature_cache=files))


if __name__=='__main__':
    main()
