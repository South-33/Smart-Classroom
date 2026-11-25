"""Privileged sparse range-anchor diagnostic; no runtime range estimator."""

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import probe, tube_bound, count_bound



def range_nodes(nodes,ray,distance):
    radial=np.linalg.norm(nodes-np.asarray(ray[1:3]),axis=1)
    return nodes[abs(radial-distance)<=probe.RADIUS+probe.EPS]


def root_range(record,ray,spec):
    role,_,_=record[0]; actor=record[1]
    origin=spec['cameras'][probe.ROLES[role]]['origin'][:2]
    sample=next(a for a in spec['actors'] if a['actor_id']==actor)['trajectory']['samples'][round(ray[0]/.125)]
    if not np.array_equal(origin,ray[1:3]) or sample['timestamp_ms']!=ray[0]*1000 or not sample['actor_present']:
        raise ValueError('anchor source differs')
    return float(np.linalg.norm(np.asarray(sample['position_m'][:2])-origin))


def evaluate(scene,history,events,spec,floor,doorway,grid):
    records=scene['records']; oracle={tuple(e) for e in scene['oracle']}
    rays=[[r[:5] for r in run['predicted']] for run in history]
    nodes=[[tube_bound.tube_nodes(grid,r) for r in run] for run in rays]
    first=[root_range(record,r[0],spec) for record,r in zip(records,rays,strict=True)]
    last=[root_range(record,r[-1],spec) for record,r in zip(records,rays,strict=True)]
    edges=[]
    for i,j in scene['candidates']:
        trace=rays[i]+rays[j]; candidates=nodes[i]+nodes[j]
        candidates[0]=range_nodes(candidates[0],trace[0],first[i])
        candidates[-1]=range_nodes(candidates[-1],trace[-1],last[j])
        w=probe.witnesses(trace,floor,doorway,nodes=candidates,ray_tolerance=probe.RADIUS,include_incomplete=True)
        for path in w.values():
            for k,d in ((0,first[i]),(-1,last[j])):
                if abs(np.linalg.norm(np.asarray(path['points'][k])-trace[k][1:3])-d)>probe.RADIUS+probe.EPS:
                    raise ValueError('witness exceeds anchor range')
        direction='entry' if records[j][0][0]==0 else 'exit'
        edges.append(dict(edge=[i,j],direction=direction,ray_count=len(trace),
                          anchor_ranges_m=[first[i],last[j]],anchor_node_counts=[len(candidates[0]),len(candidates[-1])],
                          desired_witness=direction+'_once' in w,
                          no_cross_witness=bool({'outside_or_band','inside_or_band'}&w.keys()),hypotheses=w))
    return count_bound.evaluate(records,edges,oracle,events)
