"""Measured local body envelopes for cheap native-tick route preflight.

Conservative for the sampled poses, not a bound on new IK, animation, or
between-tick motion. A possible overlap is not a collision verdict.
"""
import numpy as np


def _trajectory(samples):
    root=np.asarray([s['position_m'][:2] for s in samples],dtype=float)
    forward=np.asarray([s['heading_xy'] for s in samples],dtype=float)
    present=np.asarray([s['actor_present'] for s in samples],dtype=bool)
    if root.shape!=forward.shape or root.ndim!=2 or root.shape[1]!=2 or not np.isfinite(root).all() or not np.isfinite(forward).all():
        raise ValueError('invalid trajectory')
    norm=np.linalg.norm(forward,axis=1)
    if np.any(norm<=1e-9): raise ValueError('zero heading')
    forward=forward/norm[:,None]
    return root,forward,np.column_stack((-forward[:,1],forward[:,0])),present


def measure(vertices,samples):
    root,f,l,present=_trajectory(samples)
    v=np.asarray(vertices,dtype=float)
    if v.ndim!=3 or v.shape[0]!=len(root) or v.shape[2]!=3 or not v.shape[1] or not np.isfinite(v).all() or not present.any():
        raise ValueError('invalid evaluated surfaces')
    delta=v[:,:,:2]-root[:,None,:]
    local=np.stack((np.einsum('tvi,ti->tv',delta,f),np.einsum('tvi,ti->tv',delta,l),v[:,:,2]),axis=-1)
    return dict(min_m=local[present].min(axis=(0,1)).tolist(),max_m=local[present].max(axis=(0,1)).tolist(),samples=int(present.sum()))


def world_bounds(envelope,samples,*,margin=.01):
    root,f,l,present=_trajectory(samples)
    lo=np.asarray(envelope['min_m'],dtype=float)-margin; hi=np.asarray(envelope['max_m'],dtype=float)+margin
    if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite([lo,hi]).all() or np.any(lo>hi) or not np.isfinite(margin) or margin<0:
        raise ValueError('invalid envelope or margin')
    corners=np.asarray([(a,b) for a in (lo[0],hi[0]) for b in (lo[1],hi[1])])
    xy=root[:,None,:]+f[:,None,:]*corners[None,:,0,None]+l[:,None,:]*corners[None,:,1,None]
    return np.column_stack((xy.min(axis=1),np.full(len(root),lo[2]))),np.column_stack((xy.max(axis=1),np.full(len(root),hi[2]))),present


def screen(bounds,obstacles):
    """Return potential overlap keys; exact surface intersections are a subset."""
    names=list(bounds); scenery=[]; actor=[]
    for i,name in enumerate(names):
        lo,hi,present=bounds[name]
        for o in obstacles:
            a=np.asarray(o['min_m']); b=np.asarray(o['max_m'])
            if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all() or np.any(a>b): raise ValueError('invalid obstacle')
            hits=present & np.all((hi>=a)&(lo<=b),axis=1)
            scenery.extend((int(t),name,o['id']) for t in np.flatnonzero(hits))
        for other in names[i+1:]:
            a,b,p=bounds[other]
            hits=present&p&np.all((hi>=a)&(lo<=b),axis=1)
            actor.extend((int(t),name,other) for t in np.flatnonzero(hits))
    return dict(actor=sorted(actor),scenery=sorted(scenery))
