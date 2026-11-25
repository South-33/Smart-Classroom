import numpy as np

from pipeline.passage.experiment.contact_stepping.hold_source_probe import screen
from pipeline.passage.training.classroom_scene import reference_classroom


def test_screen_requires_complete_native_crop():
    scene, _ = reference_classroom()
    assert screen(np.zeros((360, 3)), scene) == []


def test_screen_preserves_matched_center_counts():
    scene, _ = reference_classroom()
    t = np.linspace(-1.5, 1.5, 361)
    root = np.column_stack((.5*t, .7*np.abs(t), np.ones_like(t)))
    rows = screen(root, scene)
    row = next(r for r in rows if r["yaw_deg"] == 0 and r["center_index"] == 180)
    assert row["pass_geometry"]
    assert [len(a["events"]) for a in row["arms"]] == [2, 2, 0]
