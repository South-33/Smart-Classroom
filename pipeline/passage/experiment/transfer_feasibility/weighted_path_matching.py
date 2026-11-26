"""Exact integer-weight MAP for disjoint path resources with optional nulls.

Loss/birth slots give a bipartite weighted matching relaxation. Only a
shared arrival/departure anchor can violate its resource constraints.
Branch on that anchor's usage. This is not a likelihood/partition solver.
"""
from collections import defaultdict
from numbers import Integral

import networkx as nx


def settle(proposals, weights, limit=100_000):
    """Maximize sum of integer weights, including the empty set (weight 0).

    No truth or owner information is used. Negative/zero proposals may
    remain null. Ties need not select the same set as another exact solver.
    """
    if len(weights)!=len(proposals) or any(not isinstance(w,Integral) for w in weights):
        raise ValueError('expected one integer weight per proposal')
    if limit<1:raise ValueError('positive search budget required')
    weights=list(map(int,weights))
    pairs=defaultdict(list)
    losses={};births={};row_path={}
    source_anchors=defaultdict(int);destination_anchors=defaultdict(int)
    initial=0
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
                if r in row_path and row_path[r]!=slot:raise ValueError('overlapping paths')
                row_path[r]=slot
        if weights[i]<=0:continue
        initial|=1<<i
        pairs[a,b].append(i)
        source_anchors[x]|=1<<i;destination_anchors[y]|=1<<i
    for ids in pairs.values():ids.sort(key=lambda i:(-weights[i],i))
    best=();best_weight=0;seen=set()

    def search(mask):
        nonlocal best,best_weight
        if mask in seen:return
        seen.add(mask)
        if len(seen)>limit:raise OverflowError('weighted path matching budget exceeded')
        graph=nx.Graph()
        for (a,b),ids in pairs.items():
            i=next((i for i in ids if mask&(1<<i)),None)
            if i is not None:graph.add_edge(('s',a),('d',b),weight=weights[i],proposal=i)
        selected=sorted(graph[a][b]['proposal'] for a,b in nx.max_weight_matching(graph))
        upper=sum(weights[i] for i in selected)
        if upper<=best_weight:return
        chosen=[];used=set();conflict=None
        for i in selected:
            overlaps=used.intersection(proposals[i].capacity)
            if overlaps:
                if any(tag!='anchor' for tag,_ in overlaps):raise ValueError('unexpected matching conflict')
                conflict=min(r for _,r in overlaps)
                break
            chosen.append(i);used.update(proposals[i].capacity)
        value=sum(weights[i] for i in chosen)
        if value>best_weight:best_weight=value;best=tuple(chosen)
        if conflict is None:
            if value!=upper:raise ValueError('matching witness differs')
            return
        a=source_anchors[conflict]&mask;b=destination_anchors[conflict]&mask
        if not a or not b:raise ValueError('missing conflicting anchor usage')
        # Every feasible solution excludes at least one of these usage families.
        for blocked in sorted((a,b),key=int.bit_count):
            search(mask & ~blocked)
            if best_weight>=upper:return

    search(initial)
    used=set()
    for i in best:
        if not used.isdisjoint(proposals[i].capacity):raise ValueError('invalid witness')
        used.update(proposals[i].capacity)
    if sum(weights[i] for i in best)!=best_weight:raise ValueError('invalid witness score')
    return dict(weight=best_weight,witness=sorted(best),states=len(seen))


def cardinality_ambiguity(proposals,ineligible):
    """Privileged audit: ineligible-count extrema among maximum-size sets.

    Labels are used only here, not by settle(). Ineligible is a proposal
    property; eligible duplicates need not represent distinct truth events.
    """
    if len(ineligible)!=len(proposals) or any(x not in (0,1) for x in ineligible):
        raise ValueError('expected binary proposal ineligibility')
    scale=len(proposals)+1
    low=settle(proposals,[scale-int(x) for x in ineligible])
    high=settle(proposals,[scale+int(x) for x in ineligible])
    if len(low['witness'])!=len(high['witness']):raise ValueError('cardinality differs')
    return dict(maximum=len(low['witness']),
                minimum_ineligible=sum(int(ineligible[i]) for i in low['witness']),
                maximum_ineligible=sum(int(ineligible[i]) for i in high['witness']),
                low=low,high=high)
