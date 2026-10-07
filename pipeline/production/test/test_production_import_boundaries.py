def test_runtime_bottom_contact_does_not_restore_historical_position_gate() -> None:
    from pipeline.production.doorway import touches_bottom

    far_inside = (100, 500, 300, 800)
    assert not touches_bottom(far_inside, 1000)

    assert touches_bottom((100, 950, 450, 1000), 1000)
    assert touches_bottom((600, 500, 900, 1000), 1000)
    assert touches_bottom((50, 500, 350, 1000), 1000)
