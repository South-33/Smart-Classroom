from pipeline.passage.experiment.subject_handoff_gap_reproduction import run as gap


def test_handoff_gap_arm_variants_have_unique_world_ids() -> None:
    rows = gap._tagged_items()
    world_ids = [str(item.world.world_id) for _arm, _pair, _role, item in rows]

    assert len(world_ids) == len(set(world_ids))
    for arm, _pair, _role, item in rows:
        assert str(item.world.world_id).endswith(f"-{arm.replace('_', '-')}")
