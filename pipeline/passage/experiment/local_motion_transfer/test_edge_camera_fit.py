from pipeline.passage.experiment.local_motion_transfer.edge_camera_fit import (
    DEVELOPMENT_GATE, passing,
)


def test_independent_source_must_not_open_without_development_preservation():
    assert passing({"tp": 112, "fp": 1, "fn": 6}, DEVELOPMENT_GATE["old"])
    assert not passing({"tp": 111, "fp": 0, "fn": 7}, DEVELOPMENT_GATE["old"])
    assert not passing({"tp": 20, "fp": 2, "fn": 0}, DEVELOPMENT_GATE["geometry"])
    assert passing({"tp": 9, "fp": 1, "fn": 1}, DEVELOPMENT_GATE["camera_edge"])
