import pytest

from jetson.services.tuya_panel import load_code, relay_code


@pytest.mark.parametrize(
    ("channel", "expected"),
    [(1, "switch_1"), (2, "switch_2"), (3, "switch_3"), (4, "switch_4")],
)
def test_relay_code(channel: int, expected: str) -> None:
    assert relay_code(channel) == expected


@pytest.mark.parametrize("channel", [0, 5])
def test_relay_code_rejects_out_of_range_channel(channel: int) -> None:
    with pytest.raises(ValueError):
        relay_code(channel)


@pytest.mark.parametrize(
    ("load", "expected"), [("front", "switch_1"), ("back", "switch_2")]
)
def test_load_code_uses_physically_confirmed_mapping(load: str, expected: str) -> None:
    assert load_code(load) == expected


def test_load_code_rejects_unmapped_load() -> None:
    with pytest.raises(ValueError):
        load_code("ac")
