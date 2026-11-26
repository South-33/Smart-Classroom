"""Exact maximum event cardinality for disjoint local path partitions.

Loss and birth resource tags give bipartite matching slots. The only extra
conflicts are anchors shared between an arrival and a departure. Branch on
the conflicting anchor's use, not on arbitrary event subsets. No probability
or partition-function claim.
"""
from collections import defaultdict

import networkx as nx


def maximum_path_capacity(proposals, limit=100_000):
    pairs=defaultdict(list)
    losses={};births={};anchor_path={}
    source_anchors=defaultdict(int);destination_anchors=defaultdict(int)
    for i,p in enumerate(proposals):
        a,b=p.source,p.destination
        lo=frozenset(r for tag,r in p.capacity if tag=='loss')
        hi=frozenset(r for tag,r in p.capacity if tag=='birth')
        x,y=p.anchors
        if (not lo or not hi or x not in lo or y not in hi or x==y or
                p.capacity!=frozenset([('loss',r) for r in lo]+
                                      [('birth',r) for r in hi]+
                                      [('anchor',x),('anchor',y)])):
            raise ValueError('not a disjoint path-capacity proposal')
        for slot,resources,known in ((a,lo,losses),(b,hi,births)):
            if slot in known and known[slot]!=resources:raise ValueError('path resources differ')
            known[slot]=resources
            for r in resources:
                if r in anchor_path and anchor_path[r]!=slot:raise ValueError('overlapping paths')
                anchor_path[r]=slot
        pairs[a,b].append(i)
        source_anchors[x]|=1<<i;destination_anchors[y]|=1<<i
    best=()
    seen=set()
    states=0

    def search(mask):
        nonlocal best,states
        if mask in seen:return
        seen.add(mask);states+=1
        if states>limit:raise OverflowError('path matching search budget exceeded')
        live={pair:[i for i in ids if mask&(1<<i)] for pair,ids in pairs.items()}
        live={pair:ids for pair,ids in live.items() if ids}
        g=nx.Graph()
        g.add_edges_from((('s',a),('d',b)) for a,b in live)
        left=[x for x in g if x[0]=='s']
        matching=nx.algorithms.bipartite.maximum_matching(g,top_nodes=left)
        upper=len(matching)//2
        if upper<=len(best):return
        chosen=[];used=set();conflict=None
        for a in left:
            if a not in matching:continue
            ids=live[a[1],matching[a][1]]
            j=next((i for i in ids if used.isdisjoint(proposals[i].capacity)),None)
            if j is None:
                # A conflicting anchor must be between different usage tags
                # because matching already guarantees distinct source/dest slots.
                overlaps=used.intersection(proposals[ids[0]].capacity)
                if not overlaps or any(tag!='anchor' for tag,_ in overlaps):
                    raise ValueError('unexpected matching conflict')
                conflict=min(r for _,r in overlaps)
                break
            chosen.append(j);used.update(proposals[j].capacity)
        if len(chosen)>len(best):best=tuple(chosen)
        if conflict is None:
            if len(chosen)!=upper:raise ValueError('matching witness differs')
            return
        # At most one of these two usage families can own this anchor in
        # any feasible set. This disjunction covers all feasible sets.
        a=source_anchors[conflict]&mask;b=destination_anchors[conflict]&mask
        if not a or not b:raise ValueError('missing conflicting anchor usage')
        for blocked in sorted((a,b),key=int.bit_count):
            search(mask & ~blocked)
            if len(best)>=upper:return

    search((1<<len(proposals))-1)
    used=set()
    for i in best:
        if not used.isdisjoint(proposals[i].capacity):raise ValueError('invalid witness')
        used.update(proposals[i].capacity)
    return dict(maximum=len(best),witness=sorted(best),states=states)
