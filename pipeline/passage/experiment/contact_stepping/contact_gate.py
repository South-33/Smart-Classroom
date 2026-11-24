"""Evaluate the nine frozen contact-geometry checks; not a gait verdict."""
import math


def summarize(payload,count):
    rows=payload['rows']
    if [r['tick'] for r in rows]!=list(range(count)) or any(v<=0 for v in payload['sole_counts'].values()):
        raise ValueError('incomplete contact evidence')
    feet=[f for r in rows for f in r['feet'].values()]
    planted=[f for f in feet if f['target']['stance']]
    slip=[f['planted_step_m'] for f in planted if f['planted_step_m'] is not None]
    metrics=dict(ticks=count,step_bounds=payload['bounds'],sole_counts=payload['sole_counts'],
        max_root_error_m=max(r['root_error_m'] for r in rows),
        max_reach_error_m=max(f['reach_error_m'] for f in feet),
        max_pelvis_drop_m=max(r['pelvis_drop_m'] for r in rows),
        max_pelvis_step_m=max(abs(a['pelvis_drop_m']-b['pelvis_drop_m']) for a,b in zip(rows,rows[1:])),
        min_mesh_z_m=min(r['ground_min_z_m'] for r in rows),
        max_planted_lowest_z_m=max(f['sole_z_range_m'][0] for f in planted),
        max_planted_step_m=max(slip),planted_comparisons=len(slip),
        max_knee_flexion_deg=max(f['knee_flexion_deg'] for f in feet),
        min_ankle_separation_m=min(math.dist(r['feet']['l']['ankle'],r['feet']['r']['ankle']) for r in rows),
        unsupported_ticks=sum(not any(f['target']['stance'] for f in r['feet'].values()) for r in rows))
    if any(not math.isfinite(v) for v in metrics.values() if isinstance(v,(int,float))):
        raise ValueError('nonfinite summary')
    checks=dict(root=metrics['max_root_error_m']<=1e-4,reach=metrics['max_reach_error_m']<=.005,
        ground=metrics['min_mesh_z_m']>=-.01,contact=metrics['max_planted_lowest_z_m']<=.01,
        slip=metrics['max_planted_step_m']<=.015,pelvis=metrics['max_pelvis_drop_m']<=.12 and metrics['max_pelvis_step_m']<=.05,
        knee=metrics['max_knee_flexion_deg']<=100,separation=metrics['min_ankle_separation_m']>=.08,
        support=metrics['unsupported_ticks']==0)
    return dict(metrics=metrics,checks=checks,passed=all(checks.values()))
