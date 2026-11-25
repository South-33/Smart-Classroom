import pytest

from pipeline.passage.benchmark.mask_scope import ROLES, validate_mask_scope


def fixture():
    spec = {'actors': [dict(actor_id=name, trajectory={'samples': [dict(source_frame=i, actor_present=True) for i in range(2)]}) for name in ('target', 'passby')]}
    manifest = {'source_frames': 2, 'actor_masks': [dict(actor_id=name, source_frame=i, role=role, path=f'{name}-{i}-{role}.png') for name in ('target', 'passby') for i in range(2) for role in ROLES]}
    return spec, manifest


def test_missing_background_actor_fails_before_pixels_are_read():
    spec, manifest = fixture()
    target = {('target', 0, role) for role in ROLES}
    background = {('passby', 1, role) for role in ROLES}
    with pytest.raises(ValueError, match='omits required keys.*passby'):
        validate_mask_scope(spec, manifest, target, target | background)
    paths = validate_mask_scope(spec, manifest, target | background, target | background)
    assert paths[('passby', 1, 'inside')] == 'passby-1-inside.png'
    assert paths.keys() == target | background


def test_manifest_missing_and_duplicate_keys_fail():
    spec, manifest = fixture()
    row = manifest['actor_masks'].pop()
    with pytest.raises(ValueError, match='manifest mask coverage differs'):
        validate_mask_scope(spec, manifest, (), ())
    manifest['actor_masks'].extend([row, row])
    with pytest.raises(ValueError, match='duplicate manifest mask key'):
        validate_mask_scope(spec, manifest, (), ())


def test_unknown_and_absent_samples_fail():
    spec, manifest = fixture()
    with pytest.raises(ValueError, match='unknown keys'):
        validate_mask_scope(spec, manifest, [('passby', 2, 'inside')], ())
    spec['actors'][1]['trajectory']['samples'][1]['actor_present'] = False
    with pytest.raises(ValueError, match='absent actors'):
        validate_mask_scope(spec, manifest, [('passby', 1, 'inside')], ())
