"""Cheap metadata-only coverage check before a rendered-mask audit.

This checks a measurement schedule, not rendered pixels or source digests.
Call for every selected scene before launching expensive work. The scientific
run must still verify the source bytes with the existing source reader.
"""
from collections.abc import Iterable, Mapping


ROLES = ('inside', 'outside')
MaskKey = tuple[str, int, str]


def validate_mask_scope(
    spec: Mapping,
    manifest: Mapping,
    scheduled: Iterable[MaskKey],
    required: Iterable[MaskKey],
) -> dict[MaskKey, str]:
    """Return manifest paths for a complete, explicit measurement schedule.

    Required keys come from the experiment contract (e.g. prior replay rows),
    independently of the schedule the measurement loop will consume.
    """
    actors = {}
    for actor in spec['actors']:
        name = actor['actor_id']
        samples = actor['trajectory']['samples']
        if name in actors or any(row['source_frame'] != i for i, row in enumerate(samples)):
            raise ValueError('duplicate actor or invalid trajectory clock')
        actors[name] = samples
    frames = manifest['source_frames']
    if not actors or type(frames) is not int or frames <= 0 or any(len(v) != frames for v in actors.values()):
        raise ValueError('source trajectory length differs from manifest')
    expected = {(name, i, role) for name in actors for i in range(frames) for role in ROLES}
    paths = {}
    for row in manifest['actor_masks']:
        key = (row['actor_id'], row['source_frame'], row['role'])
        if key in paths:
            raise ValueError(f'duplicate manifest mask key: {key}')
        paths[key] = row['path']
    if paths.keys() != expected:
        raise ValueError(f'manifest mask coverage differs: missing={sorted(expected-paths.keys())[:5]}, extra={sorted(paths.keys()-expected)[:5]}')
    requested = set(scheduled)
    missing = set(required) - requested
    if missing:
        raise ValueError(f'measurement schedule omits required keys: {sorted(missing)[:5]} ({len(missing)} total)')
    unknown = requested - expected
    if unknown:
        raise ValueError(f'measurement schedule contains unknown keys: {sorted(unknown)[:5]}')
    absent = {key for key in requested if not actors[key[0]][key[1]]['actor_present']}
    if absent:
        raise ValueError(f'measurement schedule contains absent actors: {sorted(absent)[:5]}')
    return {key: paths[key] for key in sorted(requested)}
