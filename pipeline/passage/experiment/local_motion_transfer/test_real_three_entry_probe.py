import pytest

from pipeline.passage.experiment.local_motion_transfer.real_three_entry_probe import (
    presence_in_brackets, score,
)


def test_separated_brackets_credit_an_event_at_most_once():
    probes = [
        dict(probe_id="entry_1", direction="entry", physical_transfer_interval_ms=[4000, 5200]),
        dict(probe_id="entry_2", direction="entry", physical_transfer_interval_ms=[5300, 6200]),
    ]
    events = [dict(direction="exit", timestamp_ms=4700),
              dict(direction="entry", timestamp_ms=4600),
              dict(direction="entry", timestamp_ms=6000)]
    observed = presence_in_brackets(events, probes)
    assert [row["found_settled_event"] for row in observed] == [True, True]
    assert [row["matched_event"]["timestamp_ms"] for row in observed] == [4600, 6000]
    assert [row["all_in_bracket_event_count"] for row in observed] == [1, 1]


def test_no_event_outside_brackets_creates_a_positive_match():
    probes = [dict(probe_id="entry_1", direction="entry",
                   physical_transfer_interval_ms=[5000, 6000])]
    events = [dict(direction="entry", timestamp_ms=4999),
              dict(direction="exit", timestamp_ms=5500),
              dict(direction="entry", timestamp_ms=6001)]
    result = presence_in_brackets(events, probes)
    assert result[0]["found_settled_event"] is False
    assert result[0]["matched_event"] is None


def test_immutable_real_result_is_not_overwritten(tmp_path):
    result = tmp_path / "result.json"
    result.write_text("existing result", encoding="utf-8")
    with pytest.raises(FileExistsError):
        score(result)
