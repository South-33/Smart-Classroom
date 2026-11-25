"""Cheap privileged clearance-state ablation, before any observable learner."""

from pipeline.passage.experiment.transfer_feasibility import probe



def eligible_edges(candidates,endpoints,mode):
    def clear(r):
        if mode=='root': return (1 if r['role']==0 else -1)*r['root_y_m']>=probe.RADIUS-probe.EPS
        if mode=='lower_range': return r['lower_bound_forces_role']
        if mode=='interval_range': return r['interval_forces_role']
        if mode=='unclipped': return not r['clipped']
        raise ValueError(mode)
    return [(i,j) for i,j in candidates if clear(endpoints[i,0]) and clear(endpoints[j,-1])]
