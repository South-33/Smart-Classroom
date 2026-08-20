from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from smartcampus.edge.operator import OperatorWindow, _live_exposure_control_values


def test_live_exposure_readback_maps_controller_values_to_camera_controls() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": True,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": 7,
            "adaptive_exposure_shutter_control_name": "exposure_time_absolute",
            "adaptive_exposure_shutter_exposure": 42,
        }
    ) == {"gain": 7, "exposure_time_absolute": 42}


def test_live_exposure_readback_ignores_unavailable_values() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": True,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": None,
            "adaptive_exposure_shutter_control_name": None,
        }
    ) == {}


def test_live_exposure_readback_does_not_replace_manual_controls() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": False,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": 7,
        }
    ) == {}


def test_identity_checkbox_sends_one_non_destructive_toggle(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = OperatorWindow(ipc_dir=tmp_path / "ipc")
    calls: list[tuple[str, dict[str, object]]] = []
    try:
        window._update_enrollment(
            {
                "state": "running",
                "identity_count": 2,
                "enabled_identity_count": 1,
                "identity_states": [
                    {"label": "alice", "enabled": True, "embedding_count": 11},
                    {"label": "bob", "enabled": False, "embedding_count": 11},
                ],
            }
        )
        window._control = lambda action, params, *_args, **_kwargs: calls.append((action, params))

        window.identity_list.item(0).setCheckState(Qt.Unchecked)

        assert calls == [("identity.set_enabled", {"label": "alice", "enabled": False})]
        assert window.identity_list.count() == 2
    finally:
        window.close()
        app.processEvents()
