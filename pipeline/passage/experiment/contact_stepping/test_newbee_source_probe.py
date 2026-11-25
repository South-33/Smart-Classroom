from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping import newbee_source_probe as probe
from pipeline.passage.experiment.contact_stepping.newbee_source_acquire import RangeZip, SIZE


def test_turn_window_uses_complete_label_and_clock():
    t = np.arange(400) * 1000 // 60
    labels = np.full((len(t), 2), "straight", dtype=object)
    labels[:, 1] = "walk"
    labels[120:180, 0] = "turn_around_clockwise"
    [window] = probe.turn_windows(t, labels)
    assert window == dict(label="turn_around_clockwise", label_start=120, label_end=179,
                          start=60, end=239, eligible=True)
    labels[62, 1] = "pavement_up"
    assert not probe.turn_windows(t, labels)[0]["eligible"]


def test_native_event_time_preserves_nonuniform_grid():
    arms = [{"events": [{"time_s": .5}, {"time_s": 2.5}], "return_gap_s": 2.0}]
    [arm] = probe.native_times(arms, np.array([100, 116, 133, 150]))
    assert arm["events"][0]["time_s"] == .008
    assert arm["events"][1]["time_s"] == .0415
    assert arm["return_gap_s"] == pytest.approx(.0335)


def test_reader_rejects_missing_or_duplicate_column(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("time,task,p,p\n0,C,1,1\n17,C,1,1\n")
    with pytest.raises(ValueError, match="missing or duplicate"):
        probe.read_columns(path, ["p"])


def test_reader_rejects_clock_gap(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("time,task,p\n0,C,1\n34,C,1\n")
    with pytest.raises(ValueError, match="timestamp grid"):
        probe.read_columns(path, ["p"])


def test_range_reader_rejects_full_get():
    class Response:
        status_code = 200
        headers = {"Content-Length": str(SIZE)}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    session = SimpleNamespace(get=lambda *a, **k: Response())
    reader = RangeZip(session)
    with pytest.raises(ValueError, match="exact byte range"):
        reader.read(32)
    assert reader.transferred == 0


def test_range_reader_refuses_unbounded_read():
    reader = RangeZip(None)
    with pytest.raises(ValueError, match="byte budget"):
        reader.read()
