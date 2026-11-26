"""Exact resource-exclusive maximum cardinality, without enumerating sets.

For diagnostic capacity only. The full conflict recurrence remains necessary
for set likelihood and gradients. A coloring bound on the compatibility
graph prunes branches that cannot beat an actual feasible witness.
"""
from collections import defaultdict


def maximum_compatible(proposals, limit=1_000_000):
    n=len(proposals)
    all_bits=(1<<n)-1
    resources=defaultdict(int)
    for i,p in enumerate(proposals):
        for r in p.capacity:
            resources[r]|=1<<i
    compatible=[]
    for i,p in enumerate(proposals):
        forbidden=1<<i
        for r in p.capacity:
            forbidden|=resources[r]
        compatible.append(all_bits & ~forbidden)
    best=()
    visited=0

    def coloring(remaining):
        """Greedy independent color classes; every clique uses <=1 per class."""
        order=[];bounds=[];color=0
        while remaining:
            color+=1
            available=remaining
            while available:
                bit=available & -available
                v=bit.bit_length()-1
                order.append(v);bounds.append(color)
                remaining^=bit
                available &= remaining & ~compatible[v]
        return order,bounds

    def expand(remaining, chosen):
        nonlocal best,visited
        visited+=1
        if visited>limit:
            raise OverflowError('maximum-cardinality search budget exceeded')
        if len(chosen)>len(best):
            best=chosen
        order,bounds=coloring(remaining)
        for v,bound in zip(reversed(order),reversed(bounds),strict=True):
            if len(chosen)+bound<=len(best):
                return
            expand(remaining & compatible[v],chosen+(v,))
            remaining &= ~(1<<v)

    expand(all_bits,())
    used=set()
    for i in best:
        if used.intersection(proposals[i].capacity):
            raise ValueError('infeasible cardinality witness')
        used.update(proposals[i].capacity)
    return dict(maximum=len(best),witness=sorted(best),states=visited)
