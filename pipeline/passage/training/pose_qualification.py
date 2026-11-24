"""Coverage and evaluated pose agreement gate for Blender diagnostics."""


def summarize(rows, actors, ticks, mesh_ticks):
    expected = {(a,t) for a in actors for t in ticks}
    if len(rows)!=len(expected) or {(r['actor'],r['tick']) for r in rows}!=expected:
        raise ValueError('incomplete actor/tick coverage')
    summary = {}
    for a in actors:
        group = [r for r in rows if r['actor']==a]
        mesh = [r for r in group if r['max_vertex_difference_m'] is not None]
        if {r['tick'] for r in mesh}!=set(mesh_ticks):
            raise ValueError('incomplete mesh coverage')
        summary[a] = dict(max_bone_difference=max(r['max_bone_difference'] for r in group),
            max_vertex_difference_m=max(r['max_vertex_difference_m'] for r in mesh),
            max_root_difference_m=max(r['max_root_difference_m'] for r in group),
            max_pose_change=max(r['pose_change_from_initial'] for r in group))
    return dict(actors=summary,passed=all(v['max_bone_difference']<=1e-4 and
        v['max_vertex_difference_m']<=1e-4 and v['max_root_difference_m']<=1e-4 and
        v['max_pose_change']>.01 for v in summary.values()))
