from __future__ import annotations

from smartcampus.desktop import DesktopWindow


class _EventList:
    def __init__(self) -> None:
        self.items: list[str] = []

    def clear(self) -> None:
        self.items.clear()

    def addItem(self, value: str) -> None:
        self.items.append(value)


class _Stage:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def setOverlayLines(self, lines: list[str]) -> None:
        self.lines = list(lines)


class _WindowSurface:
    def __init__(self) -> None:
        self._current_doorway_events: list[dict] = []
        self._current_reconciled_entry_events: list[dict] = []
        self._current_passage_decision: dict | None = None
        self._dismissed_doorway_event_keys: set[tuple[object, ...]] = set()
        self._dismissed_passage_decision_keys: set[tuple[int, int]] = set()
        self.event_list = _EventList()
        self.stage_labels = {"A": _Stage()}
        self.active_camera_job_ids = {"A": "job-a"}
        self.current_job_id = "job-a"


def test_running_camera_keeps_neutral_entry_indicator_visible() -> None:
    window = _WindowSurface()

    DesktopWindow._update_events(window, [], [], None)

    assert window.stage_labels["A"].lines == ["ENTRY --"]
    assert window.event_list.items == []


def test_rejected_passage_decision_explains_why_no_entry_was_emitted() -> None:
    window = _WindowSurface()

    DesktopWindow._update_events(
        window,
        [],
        [],
        {
            "track_id": 4,
            "frame_index": 90,
            "direction": None,
            "reason": "no stable passage pattern",
            "confidence": 0.1,
        },
    )

    assert window.event_list.items == [
        "not entry | no stable passage pattern | confidence 10% | frame 90"
    ]
    assert window.stage_labels["A"].lines == ["ENTRY --"]
