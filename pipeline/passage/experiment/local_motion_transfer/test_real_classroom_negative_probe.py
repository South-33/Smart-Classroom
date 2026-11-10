import pytest

from pipeline.passage.experiment.local_motion_transfer.real_classroom_negative_probe import (
    in_interval, score,
)


def test_negative_diagnostic_excludes_model_predictions_outside_frozen_times():
    window = {"source_start_seconds": 17., "source_end_seconds": 26.}
    events = [
        dict(direction="entry", timestamp_ms=16999.),
        dict(direction="exit", timestamp_ms=17000.),
        dict(direction="entry", timestamp_ms=26000.),
        dict(direction="entry", timestamp_ms=26001.),
    ]
    assert in_interval(events, window) == events[1:3]


def test_frozen_negative_receipt_cannot_be_overwritten(tmp_path):
    path = tmp_path / "already-scored.json"
    path.write_text("preserved", encoding="utf-8")
    with pytest.raises(FileExistsError):
        score(path)
