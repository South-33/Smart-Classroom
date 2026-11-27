"""Compile a bounded complete-cover competition once for repeated scoring.

No feasibility, labels, pruning or model choices are introduced here. The
caller supplies the exact candidate paths. Singleton paths are ordinary
resources, not dropped observations. Overflow fails rather than truncates.
"""
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility import path_continuity as pc


@dataclass(frozen=True)
class CoverIndex:
    paths: tuple
    ids: np.ndarray
    valid: np.ndarray

    @classmethod
    def build(cls,n,paths,*,limit):
        paths=tuple(map(tuple,paths))
        if n<=0 or limit<=0 or len(paths)!=len(set(paths)) or any(not p or len(p)!=len(set(p)) or any(i<0 or i>=n for i in p) for p in paths):
            raise ValueError('invalid cover resources')
        lookup={p:i for i,p in enumerate(paths)}
        covers=list(islice(pc.covers(n,paths),limit+1))
        if len(covers)>limit:raise ValueError('cover limit exceeded; no truncated competition')
        if not covers:raise ValueError('no complete cover')
        ids=np.zeros((len(covers),max(map(len,covers))),np.int32);valid=np.zeros(ids.shape,bool)
        for i,c in enumerate(covers):
            ids[i,:len(c)]=[lookup[p] for p in c];valid[i,:len(c)]=True
        return cls(paths,ids,valid)

    def cover(self,i):
        return tuple(self.paths[j] for j in self.ids[i,self.valid[i]])

    def scores(self,values):
        values=np.asarray(values)
        if values.shape!=(len(self.paths),) or not np.isfinite(values).all():raise ValueError('invalid path scores')
        return np.where(self.valid,values[self.ids],0).sum(1)

    def tensors(self,device):
        """Keep on the chosen device across optimization steps."""
        return torch.as_tensor(self.ids,dtype=torch.long,device=device),torch.as_tensor(self.valid,device=device)


def tensor_scores(values,indices,valid):
    return values[indices].masked_fill(~valid,0).sum(1)
