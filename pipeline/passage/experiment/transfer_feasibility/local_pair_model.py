"""Held-family duplicate and short continuity decisions using mask geometry."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from pipeline.passage.experiment.transfer_feasibility import anonymous_capacity, spatial_continuation

BITS=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)


def pair_rows(data,obs):
    """All same-camera pairs within two ticks, without audit credit."""
    frames=defaultdict(list)
    for o in obs: frames[o['role'],o['source_frame']].append(o['index'])
    features=np.stack([o['features'].numpy() for o in obs]); boxes=data['boxes']; masks=data['masks']
    area=BITS[masks].sum(1); pairs=[]; values=[]
    for (role,t),ids in sorted(frames.items()):
        for gap in range(3):
            for i in ids:
                for j in frames.get((role,t+gap),[]):
                    if gap==0 and j<=i: continue
                    a,b=boxes[i],boxes[j]; scale=max(1.,a[3]-a[1],b[3]-b[1]); center=((b[:2]+b[2:])-(a[:2]+a[2:]))/(2*scale)
                    inter=float(BITS[np.bitwise_and(masks[i],masks[j])].sum()); ai,aj=float(area[i]),float(area[j])
                    values.append(np.r_[features[i],features[j],center,np.log(max(1.,aj)/max(1.,ai)),inter/max(1.,ai+aj-inter),inter/max(1.,min(ai,aj)),gap])
                    pairs.append((i,j,gap))
    return np.asarray(pairs,dtype=np.int32).reshape(-1,3),np.asarray(values,dtype=np.float32).reshape(-1,42)


def fit(x,y):
    x=torch.from_numpy(x); y=torch.from_numpy(y.astype(np.float32)); mean=x.mean(0); std=x.std(0).clamp_min(.02); x=(x-mean)/std
    pos=int(y.sum()); neg=len(y)-pos
    if not pos or not neg: raise ValueError('missing pair class')
    weights=torch.where(y>0,len(y)/(2*pos),len(y)/(2*neg)); torch.manual_seed(17)
    model=nn.Sequential(nn.Linear(x.shape[1],32),nn.GELU(),nn.Linear(32,32),nn.GELU(),nn.Linear(32,1)); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for _ in range(40):
        for idx in torch.randperm(len(y)).split(512):
            loss=(nn.functional.binary_cross_entropy_with_logits(model(x[idx]).squeeze(-1),y[idx],reduction='none')*weights[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval(),mean,std


def partition(obs,pairs,logits,area):
    """Complete-link same-frame collapse; finite one-to-one temporal matching."""
    scores={(int(i),int(j)):float(v) for (i,j,_),v in zip(pairs,logits,strict=True)}
    frames=defaultdict(list)
    for i,o in enumerate(obs): frames[o['role'],o['tick']].append(i)
    kept=[]; duplicates=[]
    for ids in frames.values():
        clusters=[]
        for i in sorted(ids,key=lambda i:(-int(area[i]),i)):
            for g in clusters:
                if all(scores.get(tuple(sorted((i,j))),-1)>=0 for j in g):
                    g.append(i); break
            else: clusters.append([i])
        for g in clusters:
            kept.append(g[0]); duplicates.extend((i,g[0]) for i in g[1:])
    kept.sort(); remap={i:j for j,i in enumerate(kept)}
    costs={(remap[int(i)],remap[int(j)]):1/(1+float(v)) for (i,j,gap),v in zip(pairs,logits,strict=True) if gap>0 and v>=0 and i in remap and j in remap}
    selected=spatial_continuation.assign([None]*len(kept),costs)
    next_node=dict(selected); incoming={j for i,j in selected}; groups=[]
    for i in range(len(kept)):
        if i in incoming: continue
        chain=[i]
        while chain[-1] in next_node: chain.append(next_node[chain[-1]])
        groups.append([kept[k] for k in chain])
    if sorted(i for g in groups for i in g)!=kept: raise ValueError('partition coverage')
    return groups,duplicates


def score_groups(groups,obs,roots,events):
    kept=sorted(i for g in groups for i in g); remap={i:j for j,i in enumerate(kept)}
    rows=[dict(role=obs[i]['role'],source_frame=obs[i]['tick']) for i in kept]
    ids,records,_=anonymous_capacity.graph(rows,[[remap[i] for i in g] for g in groups]); ids=[[kept[i] for i in g] for g in ids]
    return dict(groups=ids,mixed=sum(len({obs[i]['owner'] for i in g if obs[i]['owner'] is not None})>1 for g in ids),results=spatial_continuation.evaluate(dict(groups=ids,records=records),obs,roots,events))


def fixed_duplicate_partition(scene, obs, temporal_logits):
    """Replay frozen duplicate clustering; replace only temporal scores."""
    temporal = scene.pairs[:,2]>0
    if len(temporal_logits)!=int(temporal.sum()):
        raise ValueError('temporal logit coverage')
    logits = np.empty(len(scene.pairs),np.float32)
    logits[temporal] = temporal_logits
    representative = dict(scene.duplicates)
    logits[~temporal] = [1. if representative.get(i,i)==representative.get(j,j) else -1.
                         for i,j,_ in scene.pairs[~temporal].tolist()]
    groups, dropped = partition(obs,scene.pairs,logits,scene.area)
    if sorted(map(tuple,dropped))!=sorted(map(tuple,scene.duplicates)):
        raise ValueError(f'duplicate replay differs: {scene.key}')
    return groups
