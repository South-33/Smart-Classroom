"""Validate full-body inspection evidence coverage."""


def coverage(rows, count):
    if [r['tick'] for r in rows] != list(range(count)):
        raise ValueError('missing or unordered tick evidence')
    if any(r['vertex_count']<=0 or r['min_z_m']>r['max_z_m'] or r['min_image_margin']<=0 for r in rows):
        raise ValueError('invalid or clipped mesh')
    return dict(ticks=count,fully_in_frame=sum(r['min_image_margin']>0 for r in rows),
        min_image_margin=min(r['min_image_margin'] for r in rows),
        min_ground_relative_z_m=min(r['min_z_m'] for r in rows),
        max_ground_relative_lowest_z_m=max(r['min_z_m'] for r in rows))
