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


class _SummaryLabel:
    def __init__(self) -> None:
        self.text: str = ""

    def setText(self, text: str) -> None:
        self.text = text


class _WindowSurface:
    def __init__(self) -> None:
        self._current_doorway_events: list[dict] = []
        self._current_reconciled_entry_events: list[dict] = []
        self._current_passage_decision: dict | None = None
        self._current_entry_shadow_confirmation: dict | None = None
        self._current_confirmed_inside_labels: list[str] = []
        self._dismissed_doorway_event_keys: set[tuple[object, ...]] = set()
        self._dismissed_passage_decision_keys: set[tuple[int, int]] = set()
        self.event_list = _EventList()
        self.stage_labels = {"A": _Stage()}
        self.active_camera_job_ids = {"A": "job-a"}
        self.current_job_id = "job-a"
        self.inside_occupancy_summary = _SummaryLabel()
        self.status_message = _SummaryLabel()
        self.frame_summary = _SummaryLabel()
        self.frame_cache: dict[int, bytes] = {}
        self.frame_history: list[dict] = []
        self.current_frame_index = 0

    def _doorway_event_key(self, event: dict, *, reconciled: bool) -> tuple[object, ...]:
        return DesktopWindow._doorway_event_key(self, event, reconciled=reconciled)

    def _update_events(
        self,
        events: list[dict],
        reconciled_entry_events: list[dict] | None = None,
        passage_decision: dict | None = None,
        entry_shadow_confirmation: dict | None = None,
        confirmed_inside_labels: list[str] | None = None,
    ) -> None:
        DesktopWindow._update_events(
            self,
            events,
            reconciled_entry_events,
            passage_decision,
            entry_shadow_confirmation,
            confirmed_inside_labels,
        )

    def _update_tracks(self, tracks: list[dict]) -> None:
        pass

    def _set_stage_from_bytes(self, data: bytes) -> None:
        pass


def test_running_camera_keeps_neutral_entry_indicator_visible() -> None:
    window = _WindowSurface()

    DesktopWindow._update_events(window, [], [], None)

    assert window.stage_labels["A"].lines == ["ENTRY --"]
    assert window.event_list.items == []
    assert window.inside_occupancy_summary.text == "Confirmed inside: None"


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


def test_unconfirmed_entry_shadow_explains_why_no_entry_was_emitted() -> None:
    window = _WindowSurface()

    DesktopWindow._update_events(
        window,
        [],
        [],
        None,
        {
            "track_id": 12,
            "frame_index": 45,
            "confirmed": False,
            "probability": 0.22,
            "reason": "inside evidence remains ambiguous",
        },
    )

    assert window.event_list.items == [
        "inside confirmation inconclusive | inside evidence remains ambiguous | probability 22% | frame 45"
    ]


def test_clearing_shadow_confirmation_keeps_it_dismissed() -> None:
    window = _WindowSurface()
    shadow = {
        "track_id": 12,
        "frame_index": 45,
        "confirmed": False,
        "probability": 0.22,
        "reason": "inside evidence remains ambiguous",
    }
    DesktopWindow._update_events(window, [], [], None, shadow)

    DesktopWindow._clear_displayed_doorway_events(window)

    assert window.event_list.items == []
    assert (12, 45) in window._dismissed_passage_decision_keys


def test_option_a_inside_occupancy_displays_only_named_entrants() -> None:
    window = _WindowSurface()

    DesktopWindow._update_events(
        window,
        [],
        [
            {
                "status": "confirmed",
                "label": "John",
                "identity_key": "student:john",
                "confidence": 0.95,
            },
            {
                "status": "confirmed",
                "label": "Unknown",
                "identity_key": "unknown",
                "confidence": 0.88,
            },
            {
                "status": "confirmed",
                "label": "Joe",
                "identity_key": "student:joe",
                "confidence": 0.92,
            },
            {
                "status": "confirmed",
                "label": "Guest-1234",
                "identity_key": "guest:1234",
                "confidence": 0.85,
            },
        ],
        None,
        None,
        ["John", "Joe", "Unknown-2", "Guest-1234"],
    )

    assert window.inside_occupancy_summary.text == "Confirmed inside: John, Joe"


def test_frame_scrubbing_updates_events_and_inside_occupancy() -> None:
    window = _WindowSurface()
    window.frame_cache[9] = b"frame_9_bytes"
    window.frame_cache[10] = b"frame_10_bytes"
    window.frame_history = [
        {
            "frame_index": 9,
            "timestamp_ms": 300.0,
            "track_count": 0,
            "tracks": [],
            "events": [],
            "reconciled_entry_events": [],
            "confirmed_inside_labels": [],
        },
        {
            "frame_index": 10,
            "timestamp_ms": 333.3,
            "track_count": 2,
            "tracks": [],
            "events": [],
            "reconciled_entry_events": [
                {
                    "status": "confirmed",
                    "label": "Alice",
                    "identity_key": "student:alice",
                    "confidence": 0.97,
                }
            ],
            "passage_decision": None,
            "entry_shadow_confirmation": None,
            "confirmed_inside_labels": ["Alice"],
        }
    ]

    DesktopWindow._select_frame_index(window, 1)

    assert window.inside_occupancy_summary.text == "Confirmed inside: Alice"
    assert window.stage_labels["A"].lines == ["ENTERED Alice CONF 97% x1"]

    DesktopWindow._select_frame_index(window, 0)

    assert window.inside_occupancy_summary.text == "Confirmed inside: None"
    assert window.stage_labels["A"].lines == ["ENTRY --"]
