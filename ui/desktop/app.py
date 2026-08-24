from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QSizePolicy,
)

from smartcampus.runtime.ipc_contracts import ControlRequest
from smartcampus.runtime.control_ipc import send_control_request
from ui.terminal.view import TerminalView
from ui.remote.client import RemoteClient
from smartcampus.runtime.remote_resources import HostResourceSampler
from smartcampus.runtime.recorder_status import read_recorder_status
from smartcampus.runtime.preview_ipc import PreviewFrame, PreviewStreamReader, default_ipc_dir, read_status


ENGINE_SERVICE = "smartcampus-engine.service"
ENGINE_STALE_SECONDS = 3.0
TERMINAL_MIRROR_WIDTH = 600
TERMINAL_MIRROR_HEIGHT = 1024
ACTIVE_PREVIEW_INTERVAL_MS = 42
ACTIVE_STATUS_INTERVAL_MS = 500

STYLESHEET = """
QMainWindow, QWidget#root {
    background: #090e15;
    color: #dce7ee;
}
QWidget {
    color: #dce7ee;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 12.5px;
}
QLabel#muted, QLabel#hint {
    color: #718797;
    font-size: 11.5px;
}
QLabel#sectionTitle {
    color: #f1f6fa;
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: 0.2px;
}
QLabel#roomFieldLabel {
    color: #8fa4b4;
    font-size: 10.5px;
    font-weight: 650;
}
QLabel#roomRuntime {
    color: #7dd3c7;
    font-size: 11.5px;
    font-weight: 650;
}
QLabel#roomSaveState {
    color: #718797;
    font-size: 11px;
}
QLabel#errorBanner {
    background: #2d1216;
    border: 1px solid #7f232b;
    border-radius: 6px;
    color: #fca5a5;
    padding: 8px 12px;
    font-weight: 600;
}
QFrame#previewCard {
    background: #0d141d;
    border: 1px solid #1a2736;
    border-radius: 6px;
}
QFrame#metricCard {
    background: #111a24;
    border: 1px solid #1d2c3c;
    border-radius: 6px;
}
QFrame#metricCard:hover {
    background: #131e2a;
    border-color: #273b50;
}
QFrame#sectionCard {
    background: #111a24;
    border: 1px solid #1d2c3c;
    border-radius: 6px;
}
QFrame#automationStep {
    background: #0b1219;
    border: 1px solid #223444;
    border-radius: 6px;
}
QLabel#automationStepTitle {
    color: #dce7ee;
    font-size: 12px;
    font-weight: 700;
}
QLabel#ruleSummary {
    background: #0b171b;
    border: 1px solid #174943;
    border-radius: 6px;
    color: #b9ddd8;
    padding: 9px 11px;
}
QLabel#preview {
    background: #04070a;
    border: 1px solid #15202c;
    border-radius: 4px;
    color: #5e7485;
}
QLabel#metricTitle {
    color: #718797;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
QLabel#metricValue {
    color: #f1f5f9;
    font-size: 16px;
    font-weight: 600;
}
QLabel#metricDetail {
    color: #94a3b8;
    font-size: 12px;
    line-height: 1.4;
}
QLabel#resourceName {
    color: #8fa4b4;
    font-size: 11px;
    font-weight: 600;
}
QLabel#resourceValue {
    color: #dce7ee;
    font-size: 11px;
    font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
}
QProgressBar#resourceBar {
    background: #0b1219;
    border: 1px solid #1d2c3c;
    border-radius: 3px;
    min-height: 7px;
    max-height: 7px;
}
QProgressBar#resourceBar::chunk {
    background: #14b8a6;
    border-radius: 2px;
}
QPushButton {
    background: #15222e;
    border: 1px solid #283e50;
    border-radius: 5px;
    color: #dce7ee;
    font-weight: 600;
    min-height: 28px;
    padding: 2px 12px;
}
QPushButton:hover {
    background: #1d2f40;
    border-color: #3b5b75;
    color: #ffffff;
}
QPushButton:pressed {
    background: #0f1a24;
}
QPushButton:disabled {
    background: #0e161e;
    border-color: #182531;
    color: #4a5d6b;
}
QPushButton#primaryButton {
    background: #0f766e;
    border-color: #14b8a6;
    color: #ffffff;
}
QPushButton#primaryButton:hover {
    background: #115e59;
    border-color: #2dd4bf;
}
QPushButton#primaryButton:disabled {
    background: #0e161e;
    border-color: #182531;
    color: #4a5d6b;
}
QPushButton#dangerButton {
    background: #321317;
    border-color: #7f232b;
    color: #fca5a5;
}
QPushButton#dangerButton:hover {
    background: #46181e;
    border-color: #b91c1c;
    color: #fee2e2;
}
QPushButton#roomToggle {
    background: #0b1219;
    border: 1px solid #294157;
    border-radius: 6px;
    color: #b9cad6;
    min-height: 30px;
    padding: 3px 10px;
    text-align: left;
    font-weight: 650;
}
QPushButton#roomToggle:hover {
    background: #12202b;
    border-color: #3b607a;
}
QPushButton#roomToggle:checked {
    background: #0b4c49;
    border-color: #14b8a6;
    color: #ecfeff;
}
QPushButton#roomToggle:disabled {
    color: #607482;
    border-color: #233645;
}
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit {
    background: #0b1219;
    border: 1px solid #223444;
    border-radius: 4px;
    color: #e2e8f0;
    min-height: 28px;
    padding: 1px 8px;
    selection-background-color: #0f766e;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus {
    border-color: #14b8a6;
}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {
    background: #0a0f14;
    color: #4a5d6b;
}
QComboBox QAbstractItemView {
    background: #111a24;
    border: 1px solid #283e50;
    color: #dce7ee;
    selection-background-color: #0f766e;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    background: #0b1219;
    border: 1px solid #3b5266;
    border-radius: 3px;
    height: 16px;
    width: 16px;
}
QCheckBox::indicator:checked {
    background: #14b8a6;
    border-color: #14b8a6;
}
QWidget#overlayControls {
    background: #0d151e;
    border: 1px solid #1c2b3a;
    border-radius: 4px;
}
QCheckBox#overlayToggle {
    color: #a8bac7;
    spacing: 3px;
    font-size: 11px;
}
QCheckBox#overlayToggle::indicator {
    height: 12px;
    width: 12px;
}
QPushButton[toolbar="true"] {
    min-height: 26px;
    padding: 1px 5px;
    font-size: 11.5px;
}
QTabWidget::pane {
    background: #0b1219;
    border: 1px solid #1c2b3a;
    border-radius: 5px;
    top: -1px;
}
QTabBar::tab {
    background: #0f1721;
    border: 1px solid #1c2b3a;
    color: #718797;
    min-width: 44px;
    padding: 8px 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #15222e;
    border-bottom: 2px solid #14b8a6;
    color: #f1f6fa;
}
QTabBar::tab:hover:!selected {
    background: #121c27;
    color: #a0b3c2;
}
QListWidget {
    background: #0b1219;
    border: 1px solid #203142;
    border-radius: 4px;
    outline: none;
    padding: 4px;
}
QListWidget::item {
    border-radius: 4px;
    padding: 7px 10px;
}
QListWidget::item:selected {
    background: #0f766e;
    color: #ffffff;
}
QListWidget::indicator {
    background: #0b1219;
    border: 1px solid #3b5266;
    border-radius: 3px;
    height: 16px;
    width: 16px;
}
QListWidget::indicator:checked {
    background: #14b8a6;
    border-color: #14b8a6;
}
QScrollArea {
    background: transparent;
    border: none;
}
QWidget#controlsPanel, QScrollArea QWidget#qt_scrollarea_viewport {
    background: #0b1219;
}
QScrollBar:vertical {
    background: #090e15;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #243647;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #334b62;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QSplitter::handle {
    background: #090e15;
    width: 8px;
}
"""


def _service_action(action: str) -> dict[str, str]:
    if action not in {"start", "stop", "restart"}:
        raise ValueError("Unsupported service action")
    result = subprocess.run(
        ["systemctl", "--user", action, ENGINE_SERVICE],
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    state = subprocess.run(
        ["systemctl", "--user", "is-active", ENGINE_SERVICE],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    ).stdout.strip()
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"systemctl {action} failed")
    return {"action": action, "state": state or "unknown"}


def _number(value: Any, *, decimals: int = 1, suffix: str = "") -> str:
    if value is None:
        return "--"
    return f"{float(value):.{decimals}f}{suffix}"


def _short_camera_name(value: Any) -> str:
    name = str(value or "waiting").strip()
    if ":" in name:
        name = name.split(":", 1)[0].strip()
    if "(" in name:
        name = name.split("(", 1)[0].strip()
    if name.endswith(" Camera"):
        name = name[: -len(" Camera")].strip()
    return name or "waiting"


def _pose_backend_label(value: Any) -> str:
    backend = str(value or "").strip().lower()
    if backend == "yolo_pose_grid":
        return "YOLO26n-pose grid"
    if backend in {"rtmpose", "rtmpose_topdown"}:
        return "RTMPose"
    if backend == "yolo_pose":
        return "YOLO pose"
    return "Pose"


def _live_exposure_control_values(exposure: dict[str, Any]) -> dict[str, Any]:
    if not exposure.get("adaptive_exposure_enabled"):
        return {}
    values: dict[str, Any] = {}
    control_name = str(exposure.get("adaptive_exposure_control_name") or "")
    shutter_name = str(
        exposure.get("adaptive_exposure_shutter_control_name") or ""
    )
    control_value = exposure.get("adaptive_exposure_exposure")
    shutter_value = exposure.get("adaptive_exposure_shutter_exposure")
    if control_name and control_value is not None:
        values[control_name] = control_value
    if shutter_name and shutter_value is not None:
        values[shutter_name] = shutter_value
    return values


def _mib(value: Any) -> float | None:
    return None if value is None else float(value) / (1024 * 1024)


def _duration(seconds: Any) -> str:
    if seconds is None:
        return "--"
    total = max(0, int(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m"


class DesktopWindow(QMainWindow):
    def __init__(
        self,
        *,
        ipc_dir: Path,
        remote_url: str | None = None,
        remote_token: str = "",
    ) -> None:
        super().__init__()
        self.ipc_dir = ipc_dir
        self.remote = (
            None
            if remote_url is None
            else RemoteClient(remote_url, token=remote_token)
        )
        self.local_resource_sampler = HostResourceSampler() if self.remote is None else None
        self.control_path = ipc_dir / "control.sock"
        self.readers = self._create_preview_readers()
        self.sequences: dict[str, int | None] = {"A": None, "B": None}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desktop-io")
        self.tasks: list[
            tuple[
                str,
                Future[Any],
                Callable[[Any], None] | None,
                Callable[[Exception], None] | None,
            ]
        ] = []
        self.last_status: dict[str, Any] | None = None
        self.engine_pid: int | None = None
        self.pending_controls: dict[str, dict[str, Any]] = {"A": {}, "B": {}}
        self.auto_control_pending: dict[str, dict[str, Any]] = {"A": {}, "B": {}}
        # Status polling can observe the old engine state while an exposure
        # toggle is waiting in the debounce timer or in IPC. Keep the user's
        # requested state authoritative until that request is acknowledged.
        self.exposure_toggle_pending: dict[str, bool | None] = {"A": None, "B": None}
        self.preview_overlay_pending: dict[str, bool | None] = {
            "boxes": None,
            "pose": None,
            "labels": None,
        }
        self.identity_toggle_pending: dict[str, bool] = {}
        self.room_syncing = False
        self.room_status_loading = False
        self.room_pending_until = 0.0
        self.room_last_status: dict[str, Any] | None = None
        self.room_ac_dirty = False
        self.room_automation_dirty = False
        self.room_has_saved_state = False
        self.control_cache: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
        self.control_editors: dict[str, QWidget] = {}
        self.controls_loading: set[str] = set()
        self.control_retry_at: dict[str, float] = {"A": 0.0, "B": 0.0}
        self.engine_state = "offline"
        self.latest_previews: dict[str, PreviewFrame] = {}
        self.terminal_dialog: QDialog | None = None
        self.terminal_view: TerminalView | None = None
        self.setWindowTitle(
            "SmartCampus Desktop"
            if self.remote is None
            else f"SmartCampus Desktop · {self.remote.base_url}"
        )
        self.resize(1600, 900)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()

        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._refresh_previews)
        self.preview_timer.start(ACTIVE_PREVIEW_INTERVAL_MS)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._refresh_status)
        self.status_timer.start(ACTIVE_STATUS_INTERVAL_MS)
        self.room_timer = QTimer(self)
        self.room_timer.timeout.connect(self._refresh_room_status)
        self.room_timer.start(3000)
        self.task_timer = QTimer(self)
        self.task_timer.timeout.connect(self._poll_tasks)
        self.control_apply_timer = QTimer(self)
        self.control_apply_timer.setSingleShot(True)
        self.control_apply_timer.timeout.connect(self._flush_auto_controls)
        self.exposure_apply_timer = QTimer(self)
        self.exposure_apply_timer.setSingleShot(True)
        self.exposure_apply_timer.timeout.connect(self._apply_exposure_mode)
        self._refresh_previews()
        self._refresh_status()
        self._refresh_room_status()

    def _build_ui(self) -> None:
        root = QWidget(objectName="root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        self.error_banner = QLabel("", objectName="errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        layout.addWidget(self.error_banner)

        content_splitter = QSplitter(Qt.Horizontal)
        content_splitter.setChildrenCollapsible(False)
        preview_column = QWidget()
        preview_layout = QVBoxLayout(preview_column)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(8)
        self.preview_overlay_checks: dict[str, QCheckBox] = {}

        self.preview_labels: dict[str, QLabel] = {}
        self.preview_captions: dict[str, QLabel] = {}
        for slot_id in ("A", "B"):
            panel = QFrame(objectName="previewCard")
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(10, 8, 10, 10)
            panel_layout.setSpacing(6)
            caption = QLabel(f"CAMERA {slot_id} · waiting")
            caption.setObjectName("sectionTitle")
            caption.setTextFormat(Qt.RichText)
            frame = QLabel("Waiting for preview", objectName="preview")
            frame.setAlignment(Qt.AlignCenter)
            frame.setMinimumSize(480, 250)
            panel_layout.addWidget(caption)
            panel_layout.addWidget(frame, 1)
            preview_layout.addWidget(panel, 1)
            self.preview_labels[slot_id] = frame
            self.preview_captions[slot_id] = caption

        self.tabs = QTabWidget()
        self.tabs.addTab(self._diagnostics_tab(), "Health")
        self.trace_tab_index = self.tabs.addTab(self._trace_tab(), "Trace")
        self.camera_tab_index = self.tabs.addTab(self._camera_tab(), "Cameras")
        self.room_tab_index = self.tabs.addTab(self._room_tab(), "Room")
        self.tabs.addTab(self._identity_tab(), "People")
        self.tabs.currentChanged.connect(self._tab_changed)
        # Keep the five primary tabs visible beside the compact toolbar; Qt
        # otherwise adds tab-scroll buttons at the normal 1600 px layout.
        self.tabs.setMinimumWidth(520)
        overlay_controls = QWidget(objectName="overlayControls")
        overlay_layout = QHBoxLayout(overlay_controls)
        overlay_layout.setContentsMargins(4, 2, 4, 2)
        overlay_layout.setSpacing(4)
        for name, label_text in (("boxes", "Boxes"), ("pose", "Pose"), ("labels", "Names")):
            checkbox = QCheckBox(label_text, objectName="overlayToggle")
            checkbox.setToolTip("Preview rendering only; inference keeps running")
            checkbox.setChecked(True)
            checkbox.stateChanged.connect(
                lambda _state, overlay=name: self._preview_overlay_changed(overlay)
            )
            overlay_layout.addWidget(checkbox)
            self.preview_overlay_checks[name] = checkbox
        top_controls = QWidget()
        top_layout = QHBoxLayout(top_controls)
        top_layout.setContentsMargins(4, 0, 0, 0)
        top_layout.setSpacing(4)
        top_layout.addWidget(overlay_controls)
        terminal_preview = QPushButton("LCD")
        terminal_preview.setToolTip("Open a read-only mirror of the physical 600x1024 terminal")
        terminal_preview.clicked.connect(self._show_terminal_preview)
        start = QPushButton("Start")
        start.setObjectName("primaryButton")
        start.clicked.connect(lambda: self._run_service("start"))
        stop = QPushButton("Stop")
        stop.setObjectName("dangerButton")
        stop.clicked.connect(lambda: self._run_service("stop"))
        restart = QPushButton("Restart")
        restart.clicked.connect(lambda: self._run_service("restart"))
        for button in (terminal_preview, start, stop, restart):
            button.setProperty("toolbar", True)
        for button, width in ((terminal_preview, 38), (start, 50), (stop, 50), (restart, 62)):
            button.setFixedWidth(width)
        top_layout.addWidget(terminal_preview)
        top_layout.addWidget(start)
        top_layout.addWidget(stop)
        top_layout.addWidget(restart)
        self.tabs.setCornerWidget(top_controls, Qt.TopRightCorner)
        content_splitter.addWidget(preview_column)
        content_splitter.addWidget(self.tabs)
        content_splitter.setStretchFactor(0, 1)
        content_splitter.setStretchFactor(1, 2)
        content_splitter.setSizes([700, 900])
        layout.addWidget(content_splitter, 1)
        self.setCentralWidget(root)

    def _room_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(9)

        heading_row = QWidget()
        heading_layout = QHBoxLayout(heading_row)
        heading_layout.setContentsMargins(0, 0, 0, 0)
        heading = QLabel("CLASSROOM", objectName="sectionTitle")
        self.room_refresh_button = QPushButton("↻  Refresh")
        self.room_refresh_button.setFixedWidth(92)
        self.room_refresh_button.clicked.connect(self._refresh_room_status)
        heading_layout.addWidget(heading)
        heading_layout.addStretch(1)
        heading_layout.addWidget(self.room_refresh_button)
        self.room_status_label = QLabel("Connecting to the Jetson…", objectName="muted")
        self.room_status_label.setWordWrap(True)
        outer.addWidget(heading_row)
        outer.addWidget(self.room_status_label)

        device_row = QWidget()
        device_layout = QHBoxLayout(device_row)
        device_layout.setContentsMargins(0, 0, 0, 0)
        device_layout.setSpacing(9)

        lights = QFrame(objectName="sectionCard")
        lights_layout = QVBoxLayout(lights)
        lights_layout.setContentsMargins(10, 9, 10, 10)
        lights_layout.setSpacing(7)
        lights_layout.addWidget(QLabel("Lights", objectName="sectionTitle"))
        light_buttons = QWidget()
        light_buttons_layout = QHBoxLayout(light_buttons)
        light_buttons_layout.setContentsMargins(0, 0, 0, 0)
        light_buttons_layout.setSpacing(8)
        self.room_light_checks: dict[str, QPushButton] = {}
        for load, title in (("front", "Front lights"), ("back", "Back lights")):
            button = QPushButton(f"{title} · OFF", objectName="roomToggle")
            button.setCheckable(True)
            button.setMinimumWidth(135)
            button.setMaximumWidth(170)
            button.toggled.connect(
                lambda _state, selected=load: self._room_light_changed(selected)
            )
            light_buttons_layout.addWidget(button)
            self.room_light_checks[load] = button
        light_buttons_layout.addStretch(1)
        lights_layout.addWidget(light_buttons)
        device_layout.addWidget(lights, 2)

        ac = QFrame(objectName="sectionCard")
        ac_layout = QVBoxLayout(ac)
        ac_layout.setContentsMargins(10, 9, 10, 9)
        ac_layout.setSpacing(7)
        ac_header = QWidget()
        ac_header_layout = QHBoxLayout(ac_header)
        ac_header_layout.setContentsMargins(0, 0, 0, 0)
        ac_header_layout.addWidget(QLabel("Air conditioner", objectName="sectionTitle"))
        ac_header_layout.addStretch(1)
        ac_header_layout.addWidget(
            QLabel("IR control · no physical readback", objectName="hint")
        )
        ac_layout.addWidget(ac_header)

        ac_controls = QWidget()
        ac_controls_layout = QGridLayout(ac_controls)
        ac_controls_layout.setContentsMargins(0, 0, 0, 0)
        ac_controls_layout.setHorizontalSpacing(7)
        ac_controls_layout.setVerticalSpacing(3)
        self.room_ac_power = QPushButton("AC power · OFF", objectName="roomToggle")
        self.room_ac_power.setCheckable(True)
        self.room_ac_power.setMinimumWidth(135)
        self.room_ac_power.setMaximumWidth(155)
        self.room_ac_temperature = QSpinBox()
        self.room_ac_temperature.setRange(16, 30)
        self.room_ac_temperature.setSuffix(" °C")
        self.room_ac_temperature.setButtonSymbols(QAbstractSpinBox.NoButtons)
        temperature_control = QWidget()
        temperature_layout = QHBoxLayout(temperature_control)
        temperature_layout.setContentsMargins(0, 0, 0, 0)
        temperature_layout.setSpacing(5)
        self.room_temperature_down = QPushButton("−")
        self.room_temperature_down.setFixedWidth(36)
        self.room_temperature_down.clicked.connect(self.room_ac_temperature.stepDown)
        self.room_temperature_up = QPushButton("+")
        self.room_temperature_up.setFixedWidth(36)
        self.room_temperature_up.clicked.connect(self.room_ac_temperature.stepUp)
        temperature_layout.addWidget(self.room_ac_temperature, 1)
        temperature_layout.addWidget(self.room_temperature_down)
        temperature_layout.addWidget(self.room_temperature_up)
        self.room_ac_mode = QComboBox()
        for value, title in (
            ("cool", "Cool"),
            ("dry", "Dry"),
            ("fan", "Fan"),
            ("auto", "Auto"),
            ("heat", "Heat"),
        ):
            self.room_ac_mode.addItem(title, value)
        self.room_ac_fan = QComboBox()
        for value, title in (
            ("auto", "Auto"),
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
        ):
            self.room_ac_fan.addItem(title, value)
        self.room_ac_apply = QPushButton("Apply AC settings", objectName="primaryButton")
        self.room_ac_apply.setMinimumWidth(145)
        self.room_ac_apply.setMaximumWidth(180)
        self.room_ac_apply.clicked.connect(self._apply_room_ac)
        for column, title in enumerate(("Power", "Temperature", "Mode", "Fan")):
            ac_controls_layout.addWidget(
                QLabel(title, objectName="roomFieldLabel"), 0, column
            )
        ac_controls_layout.addWidget(self.room_ac_power, 1, 0)
        ac_controls_layout.addWidget(temperature_control, 1, 1)
        ac_controls_layout.addWidget(self.room_ac_mode, 1, 2)
        ac_controls_layout.addWidget(self.room_ac_fan, 1, 3)
        ac_controls_layout.addWidget(self.room_ac_apply, 1, 4)
        ac_controls_layout.setColumnStretch(1, 2)
        ac_controls_layout.setColumnStretch(2, 2)
        ac_controls_layout.setColumnStretch(3, 2)
        ac_layout.addWidget(ac_controls)

        device_layout.addWidget(ac, 5)
        outer.addWidget(device_row)

        automation = QFrame(objectName="sectionCard")
        automation_layout = QVBoxLayout(automation)
        automation_layout.setContentsMargins(10, 9, 10, 10)
        automation_layout.setSpacing(8)

        automation_header = QWidget()
        automation_header_layout = QHBoxLayout(automation_header)
        automation_header_layout.setContentsMargins(0, 0, 0, 0)
        automation_header_layout.setSpacing(10)
        automation_header_layout.addWidget(
            QLabel("Room automation", objectName="sectionTitle")
        )
        self.room_automation_runtime = QLabel("Not loaded", objectName="roomRuntime")
        automation_header_layout.addWidget(self.room_automation_runtime)
        automation_header_layout.addStretch(1)
        self.room_automation_enabled = QCheckBox("Automation on")
        automation_header_layout.addWidget(self.room_automation_enabled)
        automation_layout.addWidget(automation_header)

        steps = QWidget()
        steps_layout = QHBoxLayout(steps)
        steps_layout.setContentsMargins(0, 0, 0, 0)
        steps_layout.setSpacing(8)

        empty_step = QFrame(objectName="automationStep")
        empty_layout = QVBoxLayout(empty_step)
        empty_layout.setContentsMargins(10, 8, 10, 9)
        empty_layout.setSpacing(6)
        empty_layout.addWidget(
            QLabel("1 · WHEN THE ROOM IS EMPTY", objectName="automationStepTitle")
        )
        self.room_shutdown_enabled = QCheckBox("Turn lights and AC off")
        self.room_empty_minutes = QSpinBox()
        self.room_empty_minutes.setRange(0, 240)
        self.room_empty_minutes.setValue(15)
        self.room_empty_minutes.setSuffix(" min")
        self.room_empty_minutes.setSpecialValueText("Quick test · 3 sec")
        self.room_empty_minutes.setButtonSymbols(QAbstractSpinBox.NoButtons)
        timeout_control = QWidget()
        timeout_layout = QHBoxLayout(timeout_control)
        timeout_layout.setContentsMargins(0, 0, 0, 0)
        timeout_layout.setSpacing(5)
        self.room_timeout_down = QPushButton("−")
        self.room_timeout_down.setFixedWidth(36)
        self.room_timeout_down.clicked.connect(self.room_empty_minutes.stepDown)
        self.room_timeout_up = QPushButton("+")
        self.room_timeout_up.setFixedWidth(36)
        self.room_timeout_up.clicked.connect(self.room_empty_minutes.stepUp)
        timeout_layout.addWidget(self.room_empty_minutes, 1)
        timeout_layout.addWidget(self.room_timeout_down)
        timeout_layout.addWidget(self.room_timeout_up)
        empty_controls = QWidget()
        empty_controls_layout = QHBoxLayout(empty_controls)
        empty_controls_layout.setContentsMargins(0, 0, 0, 0)
        empty_controls_layout.setSpacing(8)
        empty_controls_layout.addWidget(self.room_shutdown_enabled)
        empty_controls_layout.addStretch(1)
        empty_controls_layout.addWidget(QLabel("After", objectName="roomFieldLabel"))
        empty_controls_layout.addWidget(timeout_control, 1)
        empty_layout.addWidget(empty_controls)
        empty_layout.addWidget(
            QLabel(
                "The timer pauses if the inside camera becomes unavailable.",
                objectName="hint",
            )
        )

        arrival_step = QFrame(objectName="automationStep")
        arrival_layout = QVBoxLayout(arrival_step)
        arrival_layout.setContentsMargins(10, 8, 10, 9)
        arrival_layout.setSpacing(6)
        arrival_layout.addWidget(
            QLabel("2 · WHEN SOMEONE RETURNS", objectName="automationStepTitle")
        )
        self.room_arrival_trigger = QComboBox()
        self.room_arrival_trigger.addItem("Anyone appears inside", "presence")
        self.room_arrival_trigger.addItem("Anyone enters through the door", "entry")
        self.room_arrival_trigger.addItem(
            "A recognized person appears or enters", "known"
        )
        self.room_arrival_action = QComboBox()
        self.room_arrival_action.addItem("Leave devices unchanged", "none")
        self.room_arrival_action.addItem(
            "Restore the setup from before shutdown", "restore"
        )
        self.room_arrival_action.addItem("Turn both lights on", "lights")
        self.room_arrival_action.addItem("Turn both lights and AC on", "lights_ac")
        arrival_fields = QWidget()
        arrival_fields_layout = QGridLayout(arrival_fields)
        arrival_fields_layout.setContentsMargins(0, 0, 0, 0)
        arrival_fields_layout.setHorizontalSpacing(7)
        arrival_fields_layout.setVerticalSpacing(3)
        arrival_fields_layout.addWidget(
            QLabel("Who triggers it", objectName="roomFieldLabel"), 0, 0
        )
        arrival_fields_layout.addWidget(
            QLabel("What happens", objectName="roomFieldLabel"), 0, 1
        )
        arrival_fields_layout.addWidget(self.room_arrival_trigger, 1, 0)
        arrival_fields_layout.addWidget(self.room_arrival_action, 1, 1)
        arrival_fields_layout.setColumnStretch(0, 1)
        arrival_fields_layout.setColumnStretch(1, 1)
        arrival_layout.addWidget(arrival_fields)
        self.room_arrival_hint = QLabel("", objectName="hint")
        self.room_arrival_hint.setWordWrap(True)
        arrival_layout.addWidget(self.room_arrival_hint)

        steps_layout.addWidget(empty_step, 1)
        steps_layout.addWidget(arrival_step, 1)
        automation_layout.addWidget(steps)

        self.room_automation_summary = QLabel("", objectName="ruleSummary")
        self.room_automation_summary.setWordWrap(True)
        automation_layout.addWidget(self.room_automation_summary)

        save_row = QWidget()
        save_layout = QHBoxLayout(save_row)
        save_layout.setContentsMargins(0, 0, 0, 0)
        save_layout.setSpacing(9)
        self.room_automation_save_state = QLabel("Not loaded", objectName="roomSaveState")
        save_layout.addWidget(self.room_automation_save_state)
        save_layout.addStretch(1)
        self.room_automation_apply = QPushButton("Save changes", objectName="primaryButton")
        self.room_automation_apply.setFixedWidth(150)
        self.room_automation_apply.clicked.connect(self._apply_room_automation)
        save_layout.addWidget(self.room_automation_apply)
        automation_layout.addWidget(save_row)
        outer.addWidget(automation)
        outer.addStretch(1)

        available = self.remote is not None
        for widget in (
            *self.room_light_checks.values(),
            self.room_ac_power,
            self.room_ac_temperature,
            self.room_ac_mode,
            self.room_ac_fan,
            self.room_temperature_down,
            self.room_temperature_up,
            self.room_ac_apply,
            self.room_automation_enabled,
            self.room_shutdown_enabled,
            self.room_empty_minutes,
            self.room_arrival_trigger,
            self.room_arrival_action,
            self.room_timeout_down,
            self.room_timeout_up,
            self.room_automation_apply,
            self.room_refresh_button,
        ):
            widget.setEnabled(available)
        if not available:
            self.room_status_label.setText(
                "Room control runs on the Jetson. Launch the desktop with --remote to use it."
            )
        else:
            self.room_ac_apply.setEnabled(False)
            self.room_automation_apply.setEnabled(False)
        self.room_ac_power.toggled.connect(self._mark_room_ac_dirty)
        self.room_ac_temperature.valueChanged.connect(self._mark_room_ac_dirty)
        self.room_ac_mode.currentIndexChanged.connect(self._mark_room_ac_dirty)
        self.room_ac_fan.currentIndexChanged.connect(self._mark_room_ac_dirty)
        for widget in (
            self.room_automation_enabled,
            self.room_shutdown_enabled,
            self.room_empty_minutes,
            self.room_arrival_trigger,
            self.room_arrival_action,
        ):
            if isinstance(widget, QCheckBox):
                widget.stateChanged.connect(self._mark_room_automation_dirty)
            elif isinstance(widget, QSpinBox):
                widget.valueChanged.connect(self._mark_room_automation_dirty)
            else:
                widget.currentIndexChanged.connect(self._mark_room_automation_dirty)
        self.room_arrival_action.currentIndexChanged.connect(self._update_arrival_hint)
        self.room_arrival_trigger.currentIndexChanged.connect(self._update_arrival_hint)
        self.room_shutdown_enabled.toggled.connect(self._update_room_automation_summary)
        self.room_automation_enabled.toggled.connect(self._update_room_automation_summary)
        self.room_empty_minutes.valueChanged.connect(self._update_room_automation_summary)
        self._update_arrival_hint()
        return panel

    def _diagnostics_tab(self) -> QWidget:
        panel = QWidget()
        self.metrics: dict[str, tuple[QLabel, QLabel]] = {}
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # Left: inference pipeline breakdown in execution order
        pipeline = self._diagnostic_column(
            "Pipeline",
            [
                ("throughput",         "Cycle / Throughput"),
                ("stage_batch_total",  "Hot Path / Batch"),
                ("stage_model",        "Model Pipeline"),
                ("stage_camera_prep",  "Camera Prep (parallel)"),
                ("stage_recognition",  "Recognition / Identity"),
                ("stage_pad",          "PAD / Liveness"),
                ("stage_recording",    "Recording Path"),
                ("stage_background",   "Background / Sidecars"),
            ],
            value_font_size=16,
        )
        # Right side: hardware status in large cards.
        jetson = self._diagnostic_column(
            "Jetson",
            [
                ("jetson_uptime",  "Runtime & Uptime"),
                ("jetson_memory",  "Memory & Pressure"),
                ("jetson_thermal", "Thermals & Headroom"),
                ("jetson_clock",   "Clocks & Throttle"),
            ],
            value_font_size=18,
        )
        self._append_live_resource_cards(jetson)
        layout.addWidget(pipeline, 3)
        layout.addWidget(jetson, 2)
        return panel

    def _diagnostic_column(
        self,
        title: str,
        rows: list[tuple[str, str]],
        *,
        value_font_size: int = 16,
    ) -> QWidget:
        content = QWidget(objectName="controlsPanel")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 2, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(QLabel(title, objectName="sectionTitle"))
        for key, label in rows:
            card = QFrame(objectName="metricCard")
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(11, 7, 11, 7)
            card_layout.setSpacing(2)
            card_layout.addWidget(QLabel(label, objectName="metricTitle"))
            value = QLabel("--", objectName="metricValue")
            value.setTextFormat(Qt.RichText)
            value.setStyleSheet(f"font-size: {value_font_size}px; font-weight: 600;")
            detail = QLabel("--", objectName="metricDetail")
            detail.setTextFormat(Qt.RichText)
            detail.setWordWrap(True)
            detail.setMinimumWidth(0)
            card_layout.addWidget(value)
            card_layout.addWidget(detail)
            self.metrics[key] = (value, detail)
            layout.addWidget(card)
        layout.addStretch(1)
        return content

    def _trace_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        intro = QLabel(
            "Current = mean over the last 2 s. p50/p95 = the last 30 s. "
            "Cycle Accounting is the exact outer wall-time partition. Model Substages are nested inside "
            "Model Pipeline, so do not add them a second time. Rows marked WAIT are intentional cadence "
            "waits, not CPU compute; Background/Sidecar rows are off the hot path.",
            objectName="hint",
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget(objectName="controlsPanel")
        grid = QGridLayout(content)
        grid.setContentsMargins(8, 6, 8, 10)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(4, 5)

        self.trace_values: dict[str, tuple[QLabel, QLabel, QLabel]] = {}
        self.trace_units: dict[str, str] = {}
        # Absolute warning/critical boundaries only where the stage has a
        # stable operational meaning. Deferred/background work intentionally
        # has no generic threshold because it runs in detector-idle slots.
        self.trace_thresholds: dict[str, tuple[float, float]] = {
            "a_read": (40.0, 50.0),
            "b_read": (40.0, 50.0),
            "a_normalize": (0.5, 2.0),
            "b_normalize": (0.5, 2.0),
            "a_ring_publish": (2.0, 5.0),
            "b_ring_publish": (2.0, 5.0),
            "a_detector_prepare": (8.0, 12.0),
            "b_detector_prepare": (8.0, 12.0),
            "cycle_wall": (34.0, 40.0),
            "batch_wait": (30.0, 45.0),
            "batch_total": (25.0, 33.3),
            "batch_model": (25.0, 33.3),
            "model_residual": (3.0, 8.0),
            "batch_recording_hotpath": (4.0, 7.0),
            "batch_other": (2.0, 5.0),
            "yolo_pre": (3.0, 5.0),
            "yolo_infer": (15.0, 25.0),
            "yolo_post": (2.0, 5.0),
            "tracking": (3.0, 8.0),
            "recognition_prepare": (3.0, 8.0),
            "preview": (5.0, 10.0),
            "status": (100.0, 250.0),
            "remote_encode_a": (8.0, 15.0),
            "remote_encode_b": (8.0, 15.0),
        }
        sections: list[tuple[str, list[tuple[str, str, str, str]]]] = [
            (
                "CAMERA A · INSIDE",
                [
                    ("a_read", "Capture read / WAIT", "ms", "Mostly waiting for the next 30 FPS USB frame; ~33 ms is normal."),
                    ("a_normalize", "Frame normalize", "ms", "Camera-format normalization in the isolated capture process."),
                    ("a_ring_publish", "Camera ring publish", "ms", "Publish the full frame into the bounded shared camera ring."),
                    ("a_detector_prepare", "Detector resize / letterbox", "ms", "CPU prep done before the B2 scheduler wakes YOLO; overlaps the other camera/wait time."),
                    ("a_exposure", "Exposure observe", "ms", "Metering/control decision on the processed frame; hardware writes are asynchronous."),
                ],
            ),
            (
                "CAMERA B · OUTSIDE",
                [
                    ("b_read", "Capture read / WAIT", "ms", "Mostly waiting for the next 30 FPS USB frame; ~33 ms is normal."),
                    ("b_normalize", "Frame normalize", "ms", "Camera-format normalization in the isolated capture process."),
                    ("b_ring_publish", "Camera ring publish", "ms", "Publish the full frame into the bounded shared camera ring."),
                    ("b_detector_prepare", "Detector resize / letterbox", "ms", "CPU prep done before the B2 scheduler wakes YOLO; overlaps the other camera/wait time."),
                    ("b_exposure", "Exposure observe", "ms", "Metering/control decision on the processed frame; hardware writes are asynchronous."),
                ],
            ),
            (
                "CYCLE ACCOUNTING · EXACT WALL PARTITION",
                [
                    ("cycle_wall", "Full A+B cycle", "ms", "Exact scheduler wait + dispatched hot-path wall for the same batch. This is the honest 33.3 ms cadence number."),
                    ("batch_wait", "Fresh A+B pair / WAIT", "ms", "Scheduler sleeps until both cameras have a fresh prepared frame."),
                    ("batch_total", "Dispatch → frame release", "ms", "Exact main hot-path wall after a fresh pair is dispatched; excludes camera wait and background workers."),
                    ("batch_manifest", "Batch metadata manifest", "ms", "Frame/timestamp contract metadata only; no pixel hashing/copy."),
                    ("batch_model", "Model pipeline wall", "ms", "Exact process_model_batch wall covering detector, pose, tracking, recognition prepare/inline embed/resolve."),
                    ("batch_exposure", "Exposure observe · A+B", "ms", "Sum of both per-stream exposure/metering decisions on this batch."),
                    ("batch_preview_submit", "Preview queue submit · A+B", "ms", "Hot-path cost to hand the bounded preview to its latest-only worker; rendering/publish runs off-thread."),
                    ("batch_recording_hotpath", "Recording prep + submit · A+B", "ms", "True 1080p→960×540 recording resize plus metadata/queue handoff for both cameras."),
                    ("passage", "Passage reconciliation", "ms", "Model-free doorway/handoff bookkeeping after recognition state."),
                    ("batch_other", "Other / instrumentation residual", "ms", "Exact hot-path remainder after the named partitions above. Growth here catches work that is otherwise invisible."),
                ],
            ),
            (
                "MODEL SUBSTAGES",
                [
                    ("yolo_pre", "YOLO CUDA input prep", "ms", "Caller wall to enqueue/upload + BGR→RGB + HWC→CHW + FP16 normalize. Queued GPU work may finish inside the following synchronous TRT bucket; resize is already done above."),
                    ("yolo_infer", "YOLO TensorRT inference", "ms", "TensorRT detector execution for the B2 camera batch."),
                    ("yolo_post", "YOLO result decode/filter", "ms", "Copy/filter compact end-to-end detections after TensorRT."),
                    ("pose_decode", "Pose total", "ms", "Total top-down pose contribution including preprocess, accelerator inference, postprocess, and base result decode."),
                    ("pose_pre", "Pose preprocess", "ms", "Crop/grid input preparation for fresh pose instances."),
                    ("pose_infer", "Pose accelerator", "ms", "Accelerator inference for fresh pose instances."),
                    ("pose_post", "Pose postprocess", "ms", "Pose output decode and mapping back to tracked people."),
                    ("pose_fresh", "Fresh pose instances", "count", "Tracked people sent through the active pose backend in the batch."),
                    ("pose_cached", "Cached pose instances", "count", "Tracks reusing a recent pose result instead of another accelerator call."),
                    ("tracking", "Person tracking", "ms", "Per-stream tracker update after detector output."),
                    ("recognition_prepare", "Recognition prepare", "ms", "Face opportunity/crop preparation across both streams."),
                    ("inline_adaface", "Inline AdaFace", "ms", "Synchronous/direct-path embedding; production pose mode should usually be near zero."),
                    ("recognition_resolve", "Recognition resolve", "ms", "Resolve prepared observations into per-track recognition state."),
                    ("model_residual", "Model residual", "ms", "process_model_batch wall minus the named model substages. Useful for catching orchestration/copy work that regresses."),
                ],
            ),
            (
                "RECOGNITION + ACCESS",
                [
                    ("a_pad_prepare", "A · PAD crop prep", "ms", "Source-space 2.7× face expansion + 80×80 resize. Only performed when a PAD sample can actually replace pending work."),
                    ("b_pad_prepare", "B · PAD crop prep", "ms", "Source-space 2.7× face expansion + 80×80 resize. Decided tracks skip this work."),
                    ("anti_spoof", "PAD MiniFAS", "ms", "Passive anti-spoof batch. It runs only in camera slack and returns to the camera scheduler before AdaFace."),
                    ("anti_spoof_batch", "PAD batch size", "count", "B1/B2 only; the scheduler never waits for a second face."),
                    ("a_pad_live", "A · bona-fide score", "score", "MiniFAS class-1 probability for the inside camera. Policy thresholds are shown on Health."),
                    ("a_pad_spoof", "A · spoof score", "score", "Maximum attack-class probability for the inside camera."),
                    ("b_pad_live", "B · bona-fide score", "score", "MiniFAS class-1 probability for the outside camera."),
                    ("b_pad_spoof", "B · spoof score", "score", "Maximum attack-class probability for the outside camera."),
                    ("deferred_adaface", "Deferred AdaFace TRT", "ms", "Low-priority face embedding batch serviced only when no fresh detector batch is ready."),
                    ("deferred_matching", "Deferred identity match", "ms", "Identity state update after a deferred embedding batch."),
                    ("a_face_candidate", "A · face candidate prep", "ms", "Per-camera face candidate path."),
                    ("b_face_candidate", "B · face candidate prep", "ms", "Per-camera face candidate path."),
                    ("a_quality", "A · face quality gate", "ms", "Per-camera recognition quality scoring."),
                    ("b_quality", "B · face quality gate", "ms", "Per-camera recognition quality scoring."),
                    ("enrollment", "Enrollment GPU work", "ms", "Only runs in detector-idle GPU slots when enrollment work exists."),
                ],
            ),
            (
                "BACKGROUND PUBLISH + TELEMETRY",
                [
                    ("preview", "Preview render + IPC", "ms", "Background preview worker; does not sit in the detector hot path."),
                    ("recording_prepare_frame", "Recording resize / camera", "ms", "Per-camera 1080p→960×540 resize measurement. The exact A+B hot contribution is shown in Cycle Accounting."),
                    ("recording_publish", "Recording IPC publish", "ms", "Latest-only recording worker shared-memory + metadata publication; off the engine hot path."),
                    ("status", "Status snapshot publish", "ms", "Background JSON/status publisher; latest-only and intentionally off the hot path."),
                ],
            ),
            (
                "REMOTE VIEWER",
                [
                    ("remote_encode_a", "JPEG encode A", "ms", "Bridge CPU cost for one 640×360 remote frame; active only while a viewer is connected."),
                    ("remote_encode_b", "JPEG encode B", "ms", "Dark/noisy scenes often cost more because JPEG has more high-frequency detail to encode."),
                    ("remote_jpeg_a", "JPEG payload A", "KiB", "Compressed bytes per frame sent through Tailscale."),
                    ("remote_jpeg_b", "JPEG payload B", "KiB", "Compressed bytes per frame sent through Tailscale."),
                    ("remote_fps_a", "Remote output A", "FPS", "Actual encoded output cadence, not the camera-reported FPS."),
                    ("remote_fps_b", "Remote output B", "FPS", "Actual encoded output cadence, not the camera-reported FPS."),
                ],
            ),
        ]

        row = 0
        for section_name, rows in sections:
            title = QLabel(section_name, objectName="sectionTitle")
            grid.addWidget(title, row, 0, 1, 5)
            row += 1
            for column, text in enumerate(("STAGE", "CURRENT", "P50", "P95", "WHAT IT MEANS")):
                header = QLabel(text, objectName="metricTitle")
                if 1 <= column <= 3:
                    header.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                grid.addWidget(header, row, column)
            row += 1
            for key, label_text, unit, note_text in rows:
                label = QLabel(label_text, objectName="resourceName")
                current = QLabel("--", objectName="resourceValue")
                p50 = QLabel("--", objectName="resourceValue")
                p95 = QLabel("--", objectName="resourceValue")
                for value in (current, p50, p95):
                    value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    value.setMinimumWidth(62)
                note = QLabel(note_text, objectName="metricDetail")
                note.setWordWrap(True)
                grid.addWidget(label, row, 0)
                grid.addWidget(current, row, 1)
                grid.addWidget(p50, row, 2)
                grid.addWidget(p95, row, 3)
                grid.addWidget(note, row, 4)
                self.trace_values[key] = (current, p50, p95)
                self.trace_units[key] = unit
                row += 1
            row += 1
        grid.setRowStretch(row, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        return panel

    @staticmethod
    def _trace_value(value: Any, unit: str) -> str:
        if not isinstance(value, (int, float)):
            return "--"
        number = float(value)
        decimals = 2 if abs(number) < 10 else 1
        return f"{number:.{decimals}f} {unit}"

    def _set_trace_metric(self, key: str, metric: dict[str, Any] | None) -> None:
        labels = self.trace_values.get(key)
        if labels is None:
            return
        unit = self.trace_units.get(key, "ms")
        payload = metric or {}
        thresholds = self.trace_thresholds.get(key)
        for label, field in zip(labels, ("current_2s", "p50_30s", "p95_30s"), strict=True):
            value = payload.get(field)
            label.setText(self._trace_value(value, unit))
            style = ""
            if thresholds is not None and isinstance(value, (int, float)):
                warn, critical = thresholds
                if float(value) >= critical:
                    style = "color:#ef4444;font-weight:700;"
                elif float(value) >= warn:
                    style = "color:#f59e0b;font-weight:700;"
            label.setStyleSheet(style)

    def _update_trace(self, status: dict[str, Any]) -> None:
        streams = status.get("streams") or {}
        health = status.get("health") or {}
        global_stages = health.get("global_stages") or {}

        for slot_id, prefix in (("A", "a"), ("B", "b")):
            stream = streams.get(slot_id) or {}
            capture = (stream.get("capture_health") or {}).get("capture_stages") or {}
            stages = stream.get("stages") or {}
            self._set_trace_metric(f"{prefix}_read", capture.get("read_ms"))
            self._set_trace_metric(f"{prefix}_normalize", capture.get("normalize_ms"))
            self._set_trace_metric(f"{prefix}_ring_publish", capture.get("shared_publish_ms"))
            self._set_trace_metric(f"{prefix}_detector_prepare", capture.get("detector_prepare_ms"))
            self._set_trace_metric(f"{prefix}_exposure", stages.get("exposure_ms"))
            self._set_trace_metric(f"{prefix}_face_candidate", stages.get("face_candidate_ms"))
            self._set_trace_metric(f"{prefix}_quality", stages.get("quality_ms"))
            self._set_trace_metric(f"{prefix}_pad_prepare", stages.get("anti_spoof_prepare_ms"))
            self._set_trace_metric(f"{prefix}_pad_live", stages.get("anti_spoof_live_score"))
            self._set_trace_metric(f"{prefix}_pad_spoof", stages.get("anti_spoof_spoof_score"))

        for key, metric_name in (
            ("cycle_wall", "batch_cycle_ms"),
            ("batch_wait", "batch_wait_ms"),
            ("batch_total", "batch_total_ms"),
            ("batch_manifest", "batch_manifest_ms"),
            ("batch_model", "batch_model_ms"),
            ("batch_exposure", "batch_exposure_ms"),
            ("batch_preview_submit", "batch_preview_submit_ms"),
            ("batch_recording_hotpath", "batch_recording_hotpath_ms"),
            ("batch_other", "batch_other_ms"),
            ("yolo_pre", "yolo_preprocess_ms"),
            ("yolo_infer", "yolo_inference_ms"),
            ("yolo_post", "yolo_postprocess_ms"),
            ("pose_decode", "pose_decode_ms"),
            ("pose_pre", "pose_preprocess_ms"),
            ("pose_infer", "pose_inference_ms"),
            ("pose_post", "pose_postprocess_ms"),
            ("pose_fresh", "pose_fresh_count"),
            ("pose_cached", "pose_cached_count"),
            ("tracking", "tracking_ms"),
            ("recognition_prepare", "recognition_prepare_ms"),
            ("inline_adaface", "inline_adaface_ms"),
            ("recognition_resolve", "recognition_resolve_ms"),
            ("model_residual", "batch_model_residual_ms"),
            ("anti_spoof", "anti_spoof_ms"),
            ("anti_spoof_batch", "anti_spoof_batch_size"),
            ("deferred_adaface", "deferred_adaface_ms"),
            ("deferred_matching", "deferred_matching_ms"),
            ("passage", "passage_ms"),
            ("enrollment", "enrollment_ms"),
            ("preview", "preview_ms"),
            ("recording_prepare_frame", "recording_prepare_ms"),
            ("recording_publish", "recording_publish_ms"),
            ("status", "status_ms"),
        ):
            self._set_trace_metric(key, global_stages.get(metric_name))

        remote = status.get("remote_transport") or {}
        remote_metrics = remote.get("metrics") or {}
        self._set_trace_metric("remote_encode_a", remote_metrics.get("encode_A_ms"))
        self._set_trace_metric("remote_encode_b", remote_metrics.get("encode_B_ms"))
        self._set_trace_metric("remote_jpeg_a", remote_metrics.get("jpeg_A_kib"))
        self._set_trace_metric("remote_jpeg_b", remote_metrics.get("jpeg_B_kib"))
        output_fps = remote.get("output_fps") or {}
        self._set_trace_metric("remote_fps_a", output_fps.get("A"))
        self._set_trace_metric("remote_fps_b", output_fps.get("B"))

    @staticmethod
    def _resource_bar() -> QProgressBar:
        bar = QProgressBar(objectName="resourceBar")
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        return bar

    def _append_live_resource_cards(self, column: QWidget) -> None:
        layout = column.layout()
        if not isinstance(layout, QVBoxLayout):
            return
        insert_at = max(0, layout.count() - 1)

        cpu_card = QFrame(objectName="metricCard")
        cpu_layout = QVBoxLayout(cpu_card)
        cpu_layout.setContentsMargins(11, 7, 11, 7)
        cpu_layout.setSpacing(4)
        cpu_layout.addWidget(QLabel("CPU CORES", objectName="metricTitle"))
        self.cpu_core_bars: dict[int, QProgressBar] = {}
        self.cpu_core_values: dict[int, QLabel] = {}
        for core_id in range(6):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(7)
            name = QLabel(f"C{core_id}", objectName="resourceName")
            name.setFixedWidth(22)
            bar = self._resource_bar()
            value = QLabel("--% · ---- MHz", objectName="resourceValue")
            value.setFixedWidth(105)
            row.addWidget(name)
            row.addWidget(bar, 1)
            row.addWidget(value)
            cpu_layout.addLayout(row)
            self.cpu_core_bars[core_id] = bar
            self.cpu_core_values[core_id] = value
        self.cpu_load_detail = QLabel("total --% · load -- / -- / --", objectName="metricDetail")
        cpu_layout.addWidget(self.cpu_load_detail)
        layout.insertWidget(insert_at, cpu_card)
        insert_at += 1

        gpu_card = QFrame(objectName="metricCard")
        gpu_layout = QVBoxLayout(gpu_card)
        gpu_layout.setContentsMargins(11, 7, 11, 7)
        gpu_layout.setSpacing(4)
        gpu_layout.addWidget(QLabel("GPU UTILIZATION", objectName="metricTitle"))
        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(7)
        self.gpu_util_bar = self._resource_bar()
        self.gpu_util_value = QLabel("--%", objectName="resourceValue")
        self.gpu_util_value.setFixedWidth(42)
        gpu_row.addWidget(self.gpu_util_bar, 1)
        gpu_row.addWidget(self.gpu_util_value)
        gpu_layout.addLayout(gpu_row)
        self.gpu_resource_detail = QLabel("clock -- MHz", objectName="metricDetail")
        gpu_layout.addWidget(self.gpu_resource_detail)
        layout.insertWidget(insert_at, gpu_card)
        insert_at += 1

        service_card = QFrame(objectName="metricCard")
        service_layout = QVBoxLayout(service_card)
        service_layout.setContentsMargins(11, 7, 11, 7)
        service_layout.setSpacing(3)
        service_layout.addWidget(QLabel("SMARTCAMPUS SERVICE COST · 100% = 1 CPU CORE", objectName="metricTitle"))
        self.service_resource_values: dict[str, QLabel] = {}
        for name, label_text in (
            ("engine", "Engine"),
            ("terminal", "Terminal"),
            ("recorder", "Recorder"),
            ("remote", "Remote"),
            ("telemetry", "Telemetry"),
        ):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            label = QLabel(label_text, objectName="resourceName")
            label.setFixedWidth(62)
            value = QLabel("--% CPU · -- MiB", objectName="resourceValue")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(label)
            row.addWidget(value, 1)
            service_layout.addLayout(row)
            self.service_resource_values[name] = value
        layout.insertWidget(insert_at, service_card)

    def _camera_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(9)

        header = QHBoxLayout()
        self.camera_slot = QComboBox()
        self.camera_slot.addItem("Camera A", "A")
        self.camera_slot.addItem("Camera B", "B")
        self.camera_slot.currentIndexChanged.connect(self._camera_changed)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(lambda: self._request_controls(force=True))
        defaults = QPushButton("Restore defaults")
        defaults.clicked.connect(self._restore_defaults)
        header.addWidget(QLabel("Configure"))
        header.addWidget(self.camera_slot, 1)
        header.addWidget(refresh)
        header.addWidget(defaults)
        outer.addLayout(header)

        exposure_card = QFrame(objectName="sectionCard")
        exposure_layout = QHBoxLayout(exposure_card)
        exposure_copy = QVBoxLayout()
        exposure_title = QLabel("Adaptive exposure", objectName="sectionTitle")
        exposure_hint = QLabel(
            "Inside meters people, briefly rides through tracking gaps, then "
            "returns to the room target; outside meters the background scene. "
            "Applying a manual camera value disables this mode.",
            objectName="hint",
        )
        exposure_hint.setWordWrap(True)
        exposure_copy.addWidget(exposure_title)
        exposure_copy.addWidget(exposure_hint)
        self.exposure_enabled = QCheckBox("Enabled")
        self.exposure_enabled.stateChanged.connect(self._exposure_changed)
        exposure_layout.addLayout(exposure_copy, 1)
        exposure_layout.addWidget(self.exposure_enabled)
        outer.addWidget(exposure_card)

        controls_header = QHBoxLayout()
        controls_title = QLabel("Camera controls", objectName="sectionTitle")
        self.controls_status = QLabel("Controls load automatically", objectName="hint")
        controls_header.addWidget(controls_title)
        controls_header.addStretch(1)
        controls_header.addWidget(self.controls_status)
        outer.addLayout(controls_header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.controls_panel = QWidget(objectName="controlsPanel")
        self.controls_form = QFormLayout(self.controls_panel)
        self.controls_form.setContentsMargins(4, 3, 8, 3)
        self.controls_form.setHorizontalSpacing(18)
        self.controls_form.setVerticalSpacing(7)
        self.controls_form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        scroll.setWidget(self.controls_panel)
        outer.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        auto_apply_hint = QLabel(
            "Numeric changes apply on Enter or when you leave the field.",
            objectName="hint",
        )
        self.save_profile_button = QPushButton("Save applied values as startup profile")
        self.save_profile_button.setEnabled(False)
        self.save_profile_button.clicked.connect(self._save_profile)
        buttons.addWidget(auto_apply_hint)
        buttons.addStretch(1)
        buttons.addWidget(self.save_profile_button)
        outer.addLayout(buttons)
        return panel

    def _identity_tab(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(9)

        header = QHBoxLayout()
        title = QLabel("Identity registry", objectName="sectionTitle")
        self.enrollment_state = QLabel("Enrollment sync unavailable", objectName="hint")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.enrollment_state)
        outer.addLayout(header)

        self.identity_list = QListWidget()
        self.identity_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.identity_list.itemSelectionChanged.connect(self._select_identity)
        self.identity_list.itemChanged.connect(self._identity_enabled_changed)
        outer.addWidget(self.identity_list, 1)

        outer.addWidget(
            QLabel(
                "Tick an identity to include it in recognition. Unticking keeps its enrollment saved.",
                objectName="hint",
            )
        )

        identity_card = QFrame(objectName="sectionCard")
        identity_layout = QHBoxLayout(identity_card)
        identity_layout.addWidget(QLabel("Selected identity"))
        self.identity_name = QLineEdit()
        self.identity_name.setPlaceholderText("Select an identity above")
        self.identity_name.setEnabled(False)
        identity_layout.addWidget(self.identity_name, 1)
        self.rename_button = QPushButton("Rename")
        self.rename_button.setEnabled(False)
        self.rename_button.clicked.connect(self._rename_identity)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("dangerButton")
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self._delete_identity)
        identity_layout.addWidget(self.rename_button)
        identity_layout.addWidget(self.delete_button)
        outer.addWidget(identity_card)

        retry_card = QFrame(objectName="sectionCard")
        retry_layout = QHBoxLayout(retry_card)
        retry_copy = QVBoxLayout()
        retry_copy.addWidget(QLabel("Enrollment recovery", objectName="sectionTitle"))
        retry_copy.addWidget(
            QLabel("Retry a failed web enrollment by its session ID.", objectName="hint")
        )
        self.retry_session = QLineEdit()
        self.retry_session.setPlaceholderText("Convex enrollment session ID")
        retry = QPushButton("Retry")
        retry.clicked.connect(self._retry_enrollment)
        retry_layout.addLayout(retry_copy)
        retry_layout.addWidget(self.retry_session, 1)
        retry_layout.addWidget(retry)
        outer.addWidget(retry_card)
        return panel

    def _create_preview_readers(self) -> dict[str, Any]:
        if self.remote is None:
            return {
                slot: PreviewStreamReader(slot, ipc_dir=self.ipc_dir)
                for slot in ("A", "B")
            }
        return {slot: self.remote.preview_reader(slot) for slot in ("A", "B")}

    def _refresh_previews(self) -> None:
        for slot_id, reader in self.readers.items():
            item = reader.read(after_sequence=self.sequences[slot_id])
            if item is None:
                continue
            self.sequences[slot_id] = item.sequence
            self.latest_previews[slot_id] = item
            label_size = self.preview_labels[slot_id].size()
            if label_size.width() > 0 and label_size.height() > 0:
                self.preview_labels[slot_id].setPixmap(
                    self._pixmap(item.frame).scaled(
                        label_size,
                        Qt.KeepAspectRatio,
                        Qt.FastTransformation,
                    )
                )
        self._refresh_terminal_preview()

    def _reset_previews(self) -> None:
        self.sequences = {"A": None, "B": None}
        self.latest_previews = {}
        for reader in self.readers.values():
            reader.close()
        # Local PreviewStreamReader instances reopen their backing IPC files on
        # the next read. Remote readers own a background long-poll thread, so a
        # close is terminal and they must be recreated after an engine PID/state
        # reset. Without this, status kept updating while both video panes froze.
        if self.remote is not None:
            self.readers = self._create_preview_readers()
        for label in self.preview_labels.values():
            label.clear()
            label.setText("Waiting for preview")

    def _show_terminal_preview(self) -> None:
        """Open the same lightweight portrait view used by the physical LCD."""
        if self.terminal_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("SmartCampus Terminal preview")
            dialog.setModal(False)
            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            view = TerminalView(width=TERMINAL_MIRROR_WIDTH, height=TERMINAL_MIRROR_HEIGHT)
            layout.addWidget(view)
            dialog.adjustSize()
            dialog.setFixedSize(dialog.sizeHint())
            self.terminal_dialog = dialog
            self.terminal_view = view
        self.terminal_dialog.show()
        self.terminal_dialog.raise_()
        self.terminal_dialog.activateWindow()
        self._refresh_terminal_preview()

    def _refresh_terminal_preview(self) -> None:
        dialog = self.terminal_dialog
        view = self.terminal_view
        if dialog is None or view is None or not dialog.isVisible():
            return

        status = self.last_status
        state = str((status or {}).get("state") or "offline")
        engine_running = status is not None and state in {"starting", "running"}
        if not engine_running:
            view.set_camera_message(
                "PIPELINE STARTING" if state == "starting" else "PIPELINE OFFLINE"
            )
        elif not self.latest_previews:
            view.set_camera_message("WAITING FOR CAMERA FRAMES")
        else:
            for slot_id, item in self.latest_previews.items():
                view.set_camera_frame(slot_id, item.frame)
        view.set_status(status)

    @staticmethod
    def _pixmap(frame: np.ndarray) -> QPixmap:
        height, width = frame.shape[:2]
        image = QImage(
            frame.data,
            width,
            height,
            int(frame.strides[0]),
            QImage.Format_BGR888,
        )
        return QPixmap.fromImage(image)

    def _refresh_status(self) -> None:
        try:
            if self.remote is None:
                status = read_status(
                    ipc_dir=self.ipc_dir,
                    max_age_seconds=ENGINE_STALE_SECONDS,
                )
                if status is not None and self.local_resource_sampler is not None:
                    status = dict(status)
                    status["host_resources"] = self.local_resource_sampler.snapshot()
                    recorder = read_recorder_status(max_age_seconds=5.0)
                    if recorder is not None:
                        status["recorder"] = recorder
            else:
                status = self.remote.get_status()
        except Exception:
            status = None
        self.last_status = status
        if status is None:
            self.engine_pid = None
            self._reset_previews()
            self._set_engine_state("offline")
            self.error_banner.hide()
            self._metric(
                "throughput",
                "<span style='color:#ef4444;'>OFFLINE</span>",
                "<span style='color:#ef4444;'>Engine status is unavailable</span>",
            )
            self._refresh_terminal_preview()
            return

        pid = int(status["pid"]) if status.get("pid") is not None else None
        if pid != self.engine_pid:
            self.engine_pid = pid
            self._reset_previews()
            self.control_cache = {"A": [], "B": []}
            self.control_retry_at = {"A": 0.0, "B": 0.0}
            self.exposure_toggle_pending = {"A": None, "B": None}
            self.preview_overlay_pending = {
                "boxes": None,
                "pose": None,
                "labels": None,
            }
            self.exposure_apply_timer.stop()
            self.exposure_enabled.setEnabled(True)
            for checkbox in self.preview_overlay_checks.values():
                checkbox.setEnabled(True)
        state = str(status.get("state") or "unknown")
        self._set_engine_state(state, pid)
        error = status.get("error")
        self.error_banner.setText(str(error or ""))
        self.error_banner.setVisible(bool(error))

        streams = status.get("streams") or {}
        for slot_id in ("A", "B"):
            stream = streams.get(slot_id) or {}
            camera = stream.get("camera") or {}
            rate = (stream.get("processed") or {}).get("current_2s")
            capture_health = stream.get("capture_health") or {}
            capture = capture_health.get("capture") or {}
            freshness = capture_health.get("capture_freshness") or {}
            camera_rate = freshness.get("current_delivered_fps")
            if camera_rate is None:
                camera_rate = freshness.get("delivered_fps")
            if camera_rate is None:
                camera_rate = capture.get("current_2s")
            role = str(camera.get("role") or "").replace("_cam", "").upper()
            camera_name = _short_camera_name(camera.get("name"))
            resolution = self._stream_resolution(capture_health)
            sep = "<span style='color:#2a3d4f;'> │ </span>"
            self.preview_captions[slot_id].setText(
                f"<b style='color:#e2e8f0;'>{role or 'UNASSIGNED'}</b>{sep}"
                f"<span style='color:#94a3b8;'>{camera_name}</span>{sep}"
                f"<span style='color:#64748b;'>{resolution}</span>"
                f"<span style='color:#2a3d4f;'>   </span>"
                f"<span style='color:#64748b;'>Cam:</span> <span style='color:#cbd5e1;'>{_number(camera_rate)} FPS</span>"
                f"<span style='color:#2a3d4f;'> · </span>"
                f"<span style='color:#64748b;'>AI:</span> <span style='color:#cbd5e1;'>{_number(rate)} FPS</span>"
            )
            index = 0 if slot_id == "A" else 1
            self.camera_slot.setItemText(
                index,
                f"Camera {slot_id} | {role.title() or 'Unassigned'} | "
                f"{camera.get('name', 'waiting')}",
            )

        self._sync_preview_overlays(status)
        self._update_health(status)
        self._update_trace(status)
        self._update_enrollment(status.get("enrollment") or {})
        self._sync_exposure_checkbox()
        self._sync_live_exposure_controls(streams)
        if not self.control_cache[self._selected_slot()]:
            self._request_controls()
        self._refresh_terminal_preview()

    @staticmethod
    def _stream_resolution(capture_health: dict[str, Any]) -> str:
        info = capture_health.get("capture_info") or {}
        shape = info.get("frame_shape") or []
        if len(shape) >= 2:
            return f"{int(shape[1])}x{int(shape[0])}"
        width = info.get("width")
        height = info.get("height")
        return f"{int(width)}x{int(height)}" if width and height else "resolution --"

    def _set_engine_state(self, state: str, pid: Any = None) -> None:
        self.engine_state = state.lower()

    def _update_health(self, status: dict[str, Any]) -> None:  # noqa: C901
        streams = status.get("streams") or {}
        health  = status.get("health") or {}
        stages  = health.get("global_stages") or {}

        # ── colour helpers ────────────────────────────────────────────
        W   = "#f1f5f9"   # bright near-white for the primary value
        SEC = "#8fa4b4"   # muted slate-blue for secondary context
        DIM = "#4a5d6b"   # dark slate for separators
        SEP = f"<span style='color:{DIM};'> · </span>"
        def v(s: str) -> str:
            return f"<span style='color:{W};'>{s}</span>"
        def sec(s: str) -> str:
            return f"<span style='color:{SEC};'>{s}</span>"
        def amber(s: str) -> str:
            return f"<b style='color:#f59e0b;'>{s}</b>"
        def red(s: str) -> str:
            return f"<b style='color:#ef4444;'>{s}</b>"

        # ── per-stream helper ─────────────────────────────────────────
        def stream_cur(key: str) -> float:
            return max(
                float((((streams.get(s) or {}).get("stages") or {}).get(key) or {}).get("current_2s") or 0)
                for s in ("A", "B")
            )

        def stream_metric(slot: str, key: str) -> float | None:
            payload = (((streams.get(slot) or {}).get("stages") or {}).get(key) or {})
            value = payload.get("current_2s")
            return None if value is None else float(value)

        # ─── PIPELINE ────────────────────────────────────────────────

        def metric_value(name: str, field: str = "current_2s") -> float:
            payload = stages.get(name) or {}
            value = payload.get(field)
            if value is None and field == "current_2s":
                value = payload.get("p50_30s")
            return float(value or 0.0)

        def capture_value(slot: str, name: str) -> float:
            capture = ((streams.get(slot) or {}).get("capture_health") or {}).get("capture_stages") or {}
            payload = capture.get(name) or {}
            value = payload.get("current_2s")
            if value is None:
                value = payload.get("p50_30s")
            return float(value or 0.0)

        combined = sum(
            float(((streams.get(slot) or {}).get("processed") or {}).get("current_2s") or 0)
            for slot in ("A", "B")
        )
        ratio_pct = float(health.get("batching_ratio") or 0) * 100
        pipeline_uptime = _duration(health.get("uptime_seconds"))
        target_pair_fps = float(health.get("target_pair_fps") or 30.0)
        budget = 1000.0 / max(1.0, target_pair_fps)
        wait_cur = metric_value("batch_wait_ms")
        hot_cur = metric_value("batch_total_ms")
        cycle_metric = stages.get("batch_cycle_ms") or {}
        cycle_cur_raw = cycle_metric.get("current_2s")
        cycle_cur = float(cycle_cur_raw) if cycle_cur_raw is not None else wait_cur + hot_cur
        cycle_p50 = cycle_metric.get("p50_30s")
        cycle_p95 = cycle_metric.get("p95_30s")
        over_budget_ms = cycle_cur - budget
        cycle_span = (
            red(f"{cycle_cur:.1f} ms wall")
            if over_budget_ms > 2.0
            else amber(f"{cycle_cur:.1f} ms wall")
            if over_budget_ms > 0.0
            else v(f"{cycle_cur:.1f} ms wall")
        )
        ratio_part = amber(f"{ratio_pct:.0f}% paired") if ratio_pct < 95 else sec(f"{ratio_pct:.0f}% paired")
        self._metric(
            "throughput",
            f"{cycle_span}{SEP}{v(f'{combined:.1f} FPS')}",
            f"{v(f'{wait_cur:.1f}')} wait + {v(f'{hot_cur:.1f}')} hot = {v(f'{cycle_cur:.1f}')} ms"
            f"{SEP}p50 {v(_number(cycle_p50))} · p95 {v(_number(cycle_p95))} ms"
            f"{SEP}{ratio_part}{SEP}target {budget:.1f} ms{SEP}up {v(pipeline_uptime)}",
        )

        # The hot-path partition is deliberately exact at the same per-batch
        # accounting level. These current means should add back to batch_total.
        manifest_cur = metric_value("batch_manifest_ms")
        model_cur = metric_value("batch_model_ms")
        exposure_cur = metric_value("batch_exposure_ms")
        preview_submit_cur = metric_value("batch_preview_submit_ms")
        recording_hot_cur = metric_value("batch_recording_hotpath_ms")
        passage_cur = metric_value("passage_ms")
        other_cur = metric_value("batch_other_ms")
        bs = stages.get("batch_total_ms") or {}
        self._metric(
            "stage_batch_total",
            f"{v(f'{hot_cur:.1f} ms')}{SEP}{sec('dispatch → release')}",
            f"p50 {v(_number(bs.get('p50_30s')))} · p95 {v(_number(bs.get('p95_30s')))} ms{SEP}"
            f"manifest {v(f'{manifest_cur:.1f}')} + model {v(f'{model_cur:.1f}')} + exposure {v(f'{exposure_cur:.1f}')} + "
            f"preview submit {v(f'{preview_submit_cur:.1f}')} + recording {v(f'{recording_hot_cur:.1f}')} + "
            f"passage {v(f'{passage_cur:.1f}')} + other {v(f'{other_cur:.1f}')} ms",
        )

        # Model pipeline: this is the inner process_model_batch partition. It
        # exposes the residual rather than pretending the named substages are
        # a complete sum when orchestration/copy work grows.
        yolo_cur = metric_value("yolo_ms")
        pose_cur = metric_value("pose_decode_ms")
        tracking_cur = metric_value("tracking_ms")
        rec_prepare_cur = metric_value("recognition_prepare_ms")
        inline_ada_cur = metric_value("inline_adaface_ms")
        rec_resolve_cur = metric_value("recognition_resolve_ms")
        model_other_cur = metric_value("batch_model_residual_ms")
        det_cur = metric_value("detection_count")
        tracker_active_cur = metric_value("tracker_active_count")
        tracker_lost_cur = metric_value("tracker_lost_count")
        pose_fresh = metric_value("pose_fresh_count")
        pose_cached = metric_value("pose_cached_count")
        pose_backend = _pose_backend_label(health.get("human_pose_backend"))
        self._metric(
            "stage_model",
            f"{v(f'{model_cur:.1f} ms')}{SEP}{sec(f'{det_cur:.1f} raw detections/batch')}",
            f"YOLO {v(f'{yolo_cur:.1f}')} + {pose_backend} {v(f'{pose_cur:.1f}')} ({pose_fresh:.0f} fresh/{pose_cached:.0f} cached) + "
            f"tracker {v(f'{tracking_cur:.1f}')} ({tracker_active_cur:.1f} active/{tracker_lost_cur:.1f} lost) + "
            f"rec prep {v(f'{rec_prepare_cur:.1f}')} + AdaFace {v(f'{inline_ada_cur:.1f}')} + "
            f"resolve {v(f'{rec_resolve_cur:.1f}')} + other {v(f'{model_other_cur:.1f}')} ms",
        )

        # Camera preparation is parallel work in the capture processes, so it
        # must not be added to engine hot-path wall. Showing it still makes
        # camera/USB/resize regressions obvious before they inflate batch wait.
        camera_parts: dict[str, dict[str, float]] = {}
        for slot in ("A", "B"):
            camera_parts[slot] = {
                "wait": capture_value(slot, "read_ms"),
                "normalize": capture_value(slot, "normalize_ms"),
                "ring": capture_value(slot, "shared_publish_ms"),
                "detector": capture_value(slot, "detector_prepare_ms"),
            }
        camera_cpu = {
            slot: parts["normalize"] + parts["ring"] + parts["detector"]
            for slot, parts in camera_parts.items()
        }
        a_cpu_text = f"{camera_cpu['A']:.1f}"
        b_cpu_text = f"{camera_cpu['B']:.1f}"
        a_normalize_text = f"{camera_parts['A']['normalize']:.1f}"
        b_normalize_text = f"{camera_parts['B']['normalize']:.1f}"
        a_ring_text = f"{camera_parts['A']['ring']:.1f}"
        b_ring_text = f"{camera_parts['B']['ring']:.1f}"
        a_detector_text = f"{camera_parts['A']['detector']:.1f}"
        b_detector_text = f"{camera_parts['B']['detector']:.1f}"
        self._metric(
            "stage_camera_prep",
            f"A {v(a_cpu_text)} ms{SEP}B {v(b_cpu_text)} ms",
            f"normalize A/B {v(a_normalize_text)}/{v(b_normalize_text)} · "
            f"ring {v(a_ring_text)}/{v(b_ring_text)} · "
            f"detector prep {v(a_detector_text)}/{v(b_detector_text)} ms"
            f"{SEP}capture WAIT {camera_parts['A']['wait']:.1f}/{camera_parts['B']['wait']:.1f} ms (parallel/normal)",
        )

        pose_attempts = 0
        pose_accepted = 0
        for slot in ("A", "B"):
            fp = (streams.get(slot) or {}).get("face_path") or {}
            pose_attempts += int(fp.get("pose_attempts") or 0)
            pose_accepted += int(fp.get("pose_accepted") or 0)
        crop_cur = stream_cur("face_candidate_ms")
        qual_cur = stream_cur("quality_ms")
        match_cur = stream_cur("matching_ms")
        pad_health = health.get("anti_spoof") or {}
        pad_enabled = bool(pad_health.get("enabled"))
        pad_mode = str(pad_health.get("mode") or "shadow").upper()
        pad_runtime = str(pad_health.get("runtime") or "--")
        pad_prepare_cur = stream_cur("anti_spoof_prepare_ms")
        pad_cur = metric_value("anti_spoof_ms")
        pad_batch_cur = metric_value("anti_spoof_batch_size")
        pad_states = pad_health.get("track_states") or {}
        pad_status_counts = pad_health.get("status_counts") or {}
        pad_pending = int(pad_health.get("pending") or 0)
        pad_display_tracks = int(pad_health.get("display_overlap_tracks") or 0)
        pad_display_detections = int(
            pad_health.get("auxiliary_display_detections") or 0
        )
        pad_max_display_overlap = float(pad_health.get("max_display_overlap") or 0.0)
        pad_live_threshold = pad_health.get("live_threshold")
        pad_spoof_threshold = pad_health.get("spoof_threshold")
        pad_confirm_hits = int(pad_health.get("confirm_spoof_hits") or 0)
        deferred_ada_cur = metric_value("deferred_adaface_ms")
        deferred_match_cur = metric_value("deferred_matching_ms")
        enrollment = status.get("enrollment") or {}
        id_count = int(enrollment.get("identity_count") or 0)
        active_ids = int(enrollment.get("enabled_identity_count", id_count) or 0)
        if pad_enabled:
            current_live = int(pad_states.get("live") or 0)
            current_check = int(pad_states.get("suspicious") or 0)
            current_fake = int(pad_states.get("spoof") or 0)
            current_ambiguous = int(pad_states.get("ambiguous") or 0)
            current_untested = int(pad_states.get("untested") or 0)
            current_unavailable = int(pad_states.get("unavailable") or 0)
            result_live = int(pad_status_counts.get("live") or 0)
            result_check = int(pad_status_counts.get("suspicious") or 0)
            result_fake = int(pad_status_counts.get("spoof") or 0)
            result_ambiguous = int(pad_status_counts.get("ambiguous") or 0)
            pad_threshold_text = (
                f"L≥{float(pad_live_threshold):.3f} · F≥{float(pad_spoof_threshold):.3f} × {pad_confirm_hits} hits"
                if isinstance(pad_live_threshold, (int, float))
                and isinstance(pad_spoof_threshold, (int, float))
                else "thresholds --"
            )
            score_parts = []
            for slot in ("A", "B"):
                live_score = stream_metric(slot, "anti_spoof_live_score")
                spoof_score = stream_metric(slot, "anti_spoof_spoof_score")
                if live_score is None and spoof_score is None:
                    score_parts.append(f"{slot} --")
                else:
                    live_text = "--" if live_score is None else f"{live_score:.3f}"
                    spoof_text = "--" if spoof_score is None else f"{spoof_score:.3f}"
                    score_parts.append(f"{slot} L {live_text} / F {spoof_text}")
            current_check_text = amber(str(current_check)) if current_check else v("0")
            current_fake_text = red(str(current_fake)) if current_fake else v("0")
            self._metric(
                "stage_pad",
                f"{v(str(current_live))} live{SEP}{current_check_text} check{SEP}{current_fake_text} fake",
                f"current amb/untested/unavailable {v(str(current_ambiguous))}/{v(str(current_untested))}/{v(str(current_unavailable))}"
                f"{SEP}pending {v(str(pad_pending))}<br>"
                f"since restart L/C/F/A {v(str(result_live))}/{v(str(result_check))}/{v(str(result_fake))}/{v(str(result_ambiguous))}"
                f"{SEP}latest {sec(' · '.join(score_parts))}<br>"
                f"{sec(f'{pad_mode} · {pad_runtime}')} · {pad_threshold_text}"
                f"{SEP}prep {v(f'{pad_prepare_cur:.2f}')} ms · infer {v(f'{pad_cur:.2f}')} ms · B{v(f'{pad_batch_cur:.1f}')}"
                f"{SEP}display overlap {pad_display_tracks}/{pad_display_detections} (max {pad_max_display_overlap:.2f})",
            )
        else:
            self._metric(
                "stage_pad",
                sec("OFF"),
                "PAD is disabled by production policy.",
            )
        self._metric(
            "stage_recognition",
            f"{v(str(pose_accepted))} faces passed{SEP}{sec(f'{active_ids}/{id_count} IDs active')}",
            f"candidate {v(f'{crop_cur:.1f}')} · quality {v(f'{qual_cur:.1f}')} · inline Ada {v(f'{inline_ada_cur:.1f}')} · "
            f"deferred Ada {v(f'{deferred_ada_cur:.1f}')} · deferred match {v(f'{deferred_match_cur:.1f}')} · live match {v(f'{match_cur:.1f}')} ms"
            f"{SEP}{pose_attempts} face attempts",
        )

        recorder = status.get("recorder") or {}
        recorder_mode = str(recorder.get("mode") or "unknown").upper()
        recorder_fps = recorder.get("effective_fps")
        source_size = health.get("recording_source_max_size") or []
        if len(source_size) >= 2:
            source_size_text = f"{int(source_size[0])}×{int(source_size[1])}"
        else:
            sizes = recorder.get("source_frame_sizes") or {}
            first_size = sizes.get("A") or sizes.get("B") or []
            source_size_text = (
                f"{int(first_size[0])}×{int(first_size[1])}"
                if len(first_size) >= 2
                else "source --"
            )
        source_fps = health.get("recording_source_fps")
        recording_resize_cur = metric_value("recording_prepare_ms")
        recording_publish_cur = metric_value("recording_publish_ms")
        writer_drops = int(recorder.get("writer_drops") or 0)
        source_age = recorder.get("source_age_seconds")
        fps_text = "--" if recorder_fps is None else f"{float(recorder_fps):.1f}"
        source_age_text = "--" if source_age is None else f"{float(source_age):.2f}"
        self._metric(
            "stage_recording",
            f"{v(source_size_text)} source{SEP}{sec(f'{recorder_mode} {fps_text} FPS')}",
            f"source {v(_number(source_fps))} FPS{SEP}hot A+B {v(f'{recording_hot_cur:.1f}')} ms{SEP}"
            f"resize {v(f'{recording_resize_cur:.1f}')} ms/cam{SEP}IPC worker {v(f'{recording_publish_cur:.1f}')} ms/frame"
            f"{SEP}drops {v(str(writer_drops))}{SEP}source age {v(source_age_text)} s",
        )

        preview_worker_cur = metric_value("preview_ms")
        status_cur = metric_value("status_ms")
        enrollment_cur = metric_value("enrollment_ms")
        remote = status.get("remote_transport") or {}
        remote_metrics = remote.get("metrics") or {}
        remote_a = float((remote_metrics.get("encode_A_ms") or {}).get("current_2s") or 0.0)
        remote_b = float((remote_metrics.get("encode_B_ms") or {}).get("current_2s") or 0.0)
        self._metric(
            "stage_background",
            f"preview {v(f'{preview_worker_cur:.1f}')} ms{SEP}status {v(f'{status_cur:.1f}')} ms",
            f"record IPC {v(f'{recording_publish_cur:.1f}')} ms/frame{SEP}deferred Ada {v(f'{deferred_ada_cur:.1f}')} ms"
            f"{SEP}enrollment {v(f'{enrollment_cur:.1f}')} ms{SEP}remote JPEG A/B {v(f'{remote_a:.1f}')}/{v(f'{remote_b:.1f}')} ms"
            f"{SEP}{sec('off hot path / detector-idle only')}",
        )

        # ─── JETSON ──────────────────────────────────────────────────

        # Runtime & uptime (top card)
        engine_st  = str(status.get("state", "unknown"))
        restarts   = sum(
            int(((streams.get(slot) or {}).get("capture_health") or {}).get("reader_restarts") or 0)
            for slot in ("A", "B")
        )
        engine_err = status.get("error")
        st_part    = red(engine_st.upper()) if engine_st != "running" else v(engine_st.upper())
        rs_part    = red(f"{restarts} restarts") if restarts > 0 else sec("0 restarts")
        err_part   = red(str(engine_err)) if engine_err else f"<span style='color:{DIM};'>no errors</span>"
        jetson_uptime_val = health.get("system_uptime_seconds")
        jetson_uptime = _duration(
            jetson_uptime_val if jetson_uptime_val is not None else health.get("uptime_seconds")
        )
        self._metric(
            "jetson_uptime",
            f"{st_part}{SEP}{rs_part}",
            f"up {v(jetson_uptime)}{SEP}PID {v(str(status.get('pid', '--')))}{SEP}{err_part}",
        )

        # Alarm only when memory pressure is not normal.
        mem_free   = _mib(health.get("memory_available_bytes"))
        mem_total  = _mib(health.get("memory_total_bytes"))
        mem_used   = _mib(health.get("memory_used_bytes"))
        pressure   = str(health.get("memory_pressure", "unknown"))
        mem_pct    = f"{mem_used / mem_total * 100:.0f}%" if mem_used and mem_total else "--"
        rss        = _mib(health.get("process_rss_bytes"))
        cuda_alloc = _mib(health.get("pytorch_cuda_allocated_bytes"))
        cuda_peak  = _mib(health.get("pytorch_cuda_peak_reserved_bytes"))
        swap_used  = _mib(health.get("swap_used_bytes"))
        swap_total = _mib(health.get("swap_total_bytes"))
        swap_pct   = f"{swap_used / swap_total * 100:.0f}%" if swap_used and swap_total else "0%"
        pres_part  = red(pressure.upper()) if pressure != "normal" else sec(pressure.upper())
        mem_pct_span = sec(f"({mem_pct} used)")
        self._metric(
            "jetson_memory",
            f"{v(_number(mem_free, decimals=0))} MiB free{SEP}{pres_part} {mem_pct_span}",
            f"used {v(_number(mem_used, decimals=0))} / {v(_number(mem_total, decimals=0))} MiB"
            f"{SEP}RSS {v(_number(rss, decimals=0))} MiB"
            f"{SEP}CUDA {v(_number(cuda_alloc, decimals=0))}/{v(_number(cuda_peak, decimals=0))} MiB"
            f"{SEP}swap {v(_number(swap_used, decimals=0))}/{v(_number(swap_total, decimals=0))} MiB ({swap_pct})",
        )

        # Thermals are amber above 65 C and red above 72 C.
        gpu_t      = health.get("gpu_temp_c")
        cpu_t      = health.get("cpu_temp_c")
        t_val      = float(gpu_t) if gpu_t is not None else 0.0
        t_part     = red(f"{_number(gpu_t)} °C") if t_val >= 72 else amber(f"{_number(gpu_t)} °C") if t_val >= 65 else v(f"{_number(gpu_t)} °C")
        hr_t       = 70.0 - t_val
        self._metric(
            "jetson_thermal",
            f"GPU {t_part}{SEP}{sec(f'CPU {_number(cpu_t)} °C')}",
            f"thermal headroom {v(f'{hr_t:+.1f}')} °C (target < 70 °C)",
        )

        # Keep clock and power information together. Swap is
        # memory pressure and belongs in the memory card above.
        gpu_clock  = health.get("gpu_clock_hz")
        emc_clock  = health.get("emc_clock_hz")
        board_power = health.get("board_power_w")
        oc3_raw    = health.get("oc3_count", "--")
        fallback_mhz = health.get("performance_oc3_fallback_mhz")
        performance_active = bool(health.get("performance_profile_active"))
        if fallback_mhz is not None:
            clock_state = amber(f"safety {int(fallback_mhz)} MHz")
        elif performance_active:
            clock_state = sec("performance lease")
        else:
            clock_state = amber("DVFS / lease off")
        self._metric(
            "jetson_clock",
            f"{v(_number(float(gpu_clock) / 1_000_000 if gpu_clock else None, decimals=0))} MHz"
            f"{SEP}{sec(f'OC3 {oc3_raw}')}",
            f"EMC {v(_number(float(emc_clock) / 1_000_000 if emc_clock else None, decimals=0))} MHz"
            f"{SEP}board {v(_number(board_power))} W{SEP}{clock_state}",
        )
        self._update_live_resources(status.get("host_resources") or {})

    def _update_live_resources(self, resources: dict[str, Any]) -> None:
        cpu = resources.get("cpu") or {}
        seen_cores: set[int] = set()
        for item in cpu.get("cores") or []:
            try:
                core_id = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            bar = self.cpu_core_bars.get(core_id)
            value = self.cpu_core_values.get(core_id)
            if bar is None or value is None:
                continue
            seen_cores.add(core_id)
            util = item.get("util_percent")
            frequency = item.get("frequency_mhz")
            bar.setValue(0 if util is None else max(0, min(100, round(float(util)))))
            util_text = "--" if util is None else f"{float(util):.0f}"
            freq_text = "----" if frequency is None else f"{float(frequency):.0f}"
            value.setText(f"{util_text:>2}% · {freq_text:>4} MHz")
        for core_id in set(self.cpu_core_bars) - seen_cores:
            self.cpu_core_bars[core_id].setValue(0)
            self.cpu_core_values[core_id].setText("--% · ---- MHz")

        overall = cpu.get("overall_percent")
        overall_text = "--" if overall is None else f"{float(overall):.0f}"
        load_values = [cpu.get("load1"), cpu.get("load5"), cpu.get("load15")]
        load_text = " / ".join(
            "--" if value is None else f"{float(value):.2f}"
            for value in load_values
        )
        self.cpu_load_detail.setText(f"total {overall_text}% · load {load_text}")

        gpu = resources.get("gpu") or {}
        gpu_util = gpu.get("util_percent")
        gpu_clock = gpu.get("clock_mhz")
        self.gpu_util_bar.setValue(
            0 if gpu_util is None else max(0, min(100, round(float(gpu_util))))
        )
        self.gpu_util_value.setText(
            "--%" if gpu_util is None else f"{float(gpu_util):.0f}%"
        )
        self.gpu_resource_detail.setText(
            "clock -- MHz"
            if gpu_clock is None
            else f"clock {float(gpu_clock):.0f} MHz · TensorRT/CUDA engine owner"
        )

        services = resources.get("services") or {}
        for name, label in self.service_resource_values.items():
            item = services.get(name) or {}
            if item.get("active") is False:
                label.setText("off")
                continue
            cpu_percent = item.get("cpu_percent")
            memory_mib = item.get("memory_mib")
            tasks = item.get("tasks")
            cpu_text = "--" if cpu_percent is None else f"{float(cpu_percent):.1f}"
            memory_text = "--" if memory_mib is None else f"{float(memory_mib):.0f}"
            task_text = "" if tasks is None else f" · {int(tasks)}t"
            label.setText(f"{cpu_text}% CPU · {memory_text} MiB{task_text}")

    def _update_enrollment(self, enrollment: dict[str, Any]) -> None:
        count = int(enrollment.get("identity_count") or 0)
        result = str(enrollment.get("last_result") or enrollment.get("state") or "unknown")
        raw_states = enrollment.get("identity_states")
        if isinstance(raw_states, list):
            states = [
                (str(item.get("label") or ""), bool(item.get("enabled", True)))
                for item in raw_states
                if isinstance(item, dict) and str(item.get("label") or "").strip()
            ]
        else:
            states = [(str(value), True) for value in enrollment.get("identities") or []]

        effective_states: list[tuple[str, bool]] = []
        for label, server_enabled in states:
            pending = self.identity_toggle_pending.get(label)
            if pending is not None and pending == server_enabled:
                self.identity_toggle_pending.pop(label, None)
                pending = None
            effective_states.append((label, server_enabled if pending is None else pending))

        enabled_count = sum(1 for _label, enabled in effective_states if enabled)
        if not effective_states and "enabled_identity_count" in enrollment:
            enabled_count = int(enrollment.get("enabled_identity_count") or 0)
        elif not effective_states and count:
            # Compatibility with an older engine status document.
            enabled_count = count
        self.enrollment_state.setText(f"Sync {result} | {enabled_count}/{count} active")

        existing = [
            (
                self.identity_list.item(index).text(),
                self.identity_list.item(index).checkState() == Qt.Checked,
            )
            for index in range(self.identity_list.count())
        ]
        if effective_states != existing:
            selected = self.identity_name.text() if self.identity_list.selectedItems() else None
            self.identity_list.blockSignals(True)
            try:
                self.identity_list.clear()
                for label, enabled in effective_states:
                    item = QListWidgetItem(label)
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
                    item.setToolTip(
                        "Included in recognition"
                        if enabled
                        else "Enrollment saved; recognition disabled"
                    )
                    self.identity_list.addItem(item)
                if selected in {label for label, _enabled in effective_states}:
                    matches = self.identity_list.findItems(selected, Qt.MatchExactly)
                    if matches:
                        self.identity_list.setCurrentItem(matches[0])
            finally:
                self.identity_list.blockSignals(False)

    def _identity_enabled_changed(self, item: QListWidgetItem) -> None:
        label = item.text().strip()
        if not label:
            return
        enabled = item.checkState() == Qt.Checked
        previous = not enabled
        self.identity_toggle_pending[label] = enabled
        self.identity_list.setEnabled(False)
        self.identity_list.blockSignals(True)
        try:
            item.setToolTip(
                "Included in recognition"
                if enabled
                else "Enrollment saved; recognition disabled"
            )
        finally:
            self.identity_list.blockSignals(False)

        def completed(_result: dict[str, Any]) -> None:
            self.identity_list.setEnabled(True)

        def failed(exc: Exception) -> None:
            self.identity_toggle_pending.pop(label, None)
            self.identity_list.setEnabled(True)
            self.identity_list.blockSignals(True)
            try:
                item.setCheckState(Qt.Checked if previous else Qt.Unchecked)
                item.setToolTip(
                    "Included in recognition"
                    if previous
                    else "Enrollment saved; recognition disabled"
                )
            finally:
                self.identity_list.blockSignals(False)
            self._error(f"Update identity: {exc}")

        self._control(
            "identity.set_enabled",
            {"label": label, "enabled": enabled},
            completed,
            error_callback=failed,
            label="Update identity",
        )

    def _metric(self, key: str, value: str, detail: str) -> None:
        value_label, detail_label = self.metrics[key]
        value_label.setText(value)
        detail_label.setText(detail)

    def _tab_changed(self, index: int) -> None:
        if index == self.camera_tab_index:
            self._request_controls()
        elif index == self.room_tab_index:
            self._refresh_room_status()

    def _camera_changed(self, _index: int) -> None:
        slot_id = self._selected_slot()
        if self.control_cache[slot_id]:
            self._render_controls(self.control_cache[slot_id])
        else:
            self._clear_control_form()
            self.controls_status.setText("Loading controls…")
        self._sync_exposure_checkbox()
        self._request_controls()

    def _sync_live_exposure_controls(self, streams: dict[str, Any]) -> None:
        if self.tabs.currentIndex() != self.camera_tab_index:
            return
        slot_id = self._selected_slot()
        exposure = (streams.get(slot_id) or {}).get("exposure") or {}
        focus = QApplication.focusWidget()
        for name, value in _live_exposure_control_values(exposure).items():
            editor = self.control_editors.get(name)
            if editor is None or name in self.auto_control_pending[slot_id]:
                continue
            if editor.hasFocus() or (focus is not None and editor.isAncestorOf(focus)):
                continue
            editor.blockSignals(True)
            self._set_editor_value(editor, value)
            editor.blockSignals(False)

    def _selected_slot(self) -> str:
        return str(self.camera_slot.currentData() or "A")

    def _request_controls(self, *, force: bool = False) -> None:
        if self.last_status is None:
            self.controls_status.setText("Engine is offline")
            return
        slot_id = self._selected_slot()
        if slot_id in self.controls_loading:
            return
        if not force and time.monotonic() < self.control_retry_at[slot_id]:
            return
        if self.control_cache[slot_id] and not force and self.tabs.currentIndex() != self.camera_tab_index:
            return
        self.controls_loading.add(slot_id)
        self.controls_status.setText(f"Loading camera {slot_id} controls…")

        def loaded(result: dict[str, Any]) -> None:
            self.controls_loading.discard(slot_id)
            self.control_retry_at[slot_id] = 0.0
            controls = list(result.get("controls") or [])
            self.control_cache[slot_id] = controls
            if self._selected_slot() == slot_id:
                self._render_controls(controls)
                self.controls_status.setText(f"{len(controls)} controls · live readback")

        def failed(_error: Exception) -> None:
            self.controls_loading.discard(slot_id)
            self.control_retry_at[slot_id] = time.monotonic() + 1.0
            if self._selected_slot() == slot_id:
                self.controls_status.setText("Camera is starting; controls will retryâ€¦")
                QTimer.singleShot(1000, self._request_controls)

        self._control(
            "camera.controls.get",
            {"slot_id": slot_id},
            loaded,
            error_callback=failed,
            label=f"Load camera {slot_id} controls",
        )

    def _render_controls(self, controls: list[dict[str, Any]]) -> None:
        self._clear_control_form()
        for control in controls:
            name = str(control.get("name") or "")
            label = str(control.get("label") or name.replace("_", " ").title())
            editor = self._control_editor(control, name)
            self.control_editors[name] = editor

            field = QWidget()
            field_layout = QHBoxLayout(field)
            field_layout.setContentsMargins(0, 0, 0, 0)
            field_layout.setSpacing(10)
            field_layout.addWidget(editor, 1)
            minimum = control.get("minimum")
            maximum = control.get("maximum")
            default = control.get("default")
            if minimum is not None and maximum is not None:
                hint_text = f"{minimum} to {maximum}, default {default}"
            elif default is not None:
                hint_text = f"default {default}"
            else:
                hint_text = ""
            if control.get("inactive"):
                hint_text = f"{hint_text} · inactive".strip(" ·")
            hint = QLabel(hint_text, objectName="hint")
            hint.setMinimumWidth(190)
            field_layout.addWidget(hint)
            self.controls_form.addRow(label, field)
        self._update_save_profile_button()

    def _control_editor(self, control: dict[str, Any], name: str) -> QWidget:
        control_type = str(control.get("type") or "int")
        value = control.get("value")
        if control_type == "bool":
            editor = QCheckBox("Enabled")
            editor.setChecked(bool(value))
            editor.stateChanged.connect(
                lambda _state, control_name=name, widget=editor:
                self._camera_control_changed(control_name, widget)
            )
        elif control_type in {"menu", "integer_menu"}:
            editor = QComboBox()
            for option in control.get("options") or []:
                editor.addItem(str(option.get("label") or option.get("value")), option.get("value"))
            selected = editor.findData(value)
            if selected >= 0:
                editor.setCurrentIndex(selected)
            editor.currentIndexChanged.connect(
                lambda _index, control_name=name, widget=editor:
                self._camera_control_changed(control_name, widget)
            )
        else:
            editor = QSpinBox()
            editor.setRange(
                int(control.get("minimum") if control.get("minimum") is not None else -2_147_483_647),
                int(control.get("maximum") if control.get("maximum") is not None else 2_147_483_647),
            )
            editor.setSingleStep(max(1, int(control.get("step") or 1)))
            editor.setValue(int(value or 0))
            editor.setGroupSeparatorShown(True)
            # Defer parsing until Enter or focus-out. Qt then emits valueChanged
            # only when the committed value actually differs, so merely
            # visiting a field cannot disable adaptive exposure.
            editor.setKeyboardTracking(False)
            editor.valueChanged.connect(
                lambda _value, control_name=name, widget=editor:
                self._camera_control_changed(control_name, widget)
            )
        editor.setEnabled(not bool(control.get("inactive") or control.get("read_only")))
        return editor

    def _clear_control_form(self) -> None:
        while self.controls_form.rowCount():
            self.controls_form.removeRow(0)
        self.control_editors.clear()
        self._update_save_profile_button()

    @staticmethod
    def _editor_value(editor: QWidget) -> Any:
        if isinstance(editor, QCheckBox):
            return 1 if editor.isChecked() else 0
        if isinstance(editor, QComboBox):
            return editor.currentData()
        if isinstance(editor, QSpinBox):
            return editor.value()
        raise TypeError(f"Unsupported camera control editor: {type(editor).__name__}")

    def _update_save_profile_button(self) -> None:
        self.save_profile_button.setEnabled(bool(self.pending_controls[self._selected_slot()]))

    def _camera_control_changed(self, name: str, editor: QWidget) -> None:
        if not editor.isEnabled():
            return
        slot_id = self._selected_slot()
        self.auto_control_pending[slot_id][name] = self._editor_value(editor)
        self.controls_status.setText("Applying camera change...")
        self.control_apply_timer.start(25)

    def _flush_auto_controls(self) -> None:
        pending = {
            slot: dict(values)
            for slot, values in self.auto_control_pending.items()
            if values
        }
        for values in self.auto_control_pending.values():
            values.clear()
        for slot_id, changes in pending.items():
            def apply_all(changes=changes, slot_id=slot_id) -> dict[str, Any]:
                readbacks: dict[str, Any] = {}
                for name, value in changes.items():
                    result = self._send_control(
                        "camera.controls.set",
                        {"slot_id": slot_id, "name": name, "value": value},
                    )
                    readbacks[name] = result["readback"]
                return readbacks

            def applied(readbacks: dict[str, Any], slot_id=slot_id) -> None:
                self.pending_controls[slot_id].update(readbacks)
                self.exposure_toggle_pending[slot_id] = None
                if self._selected_slot() == slot_id:
                    self.exposure_apply_timer.stop()
                if self._selected_slot() == slot_id:
                    self.exposure_enabled.blockSignals(True)
                    self.exposure_enabled.setChecked(False)
                    self.exposure_enabled.blockSignals(False)
                    self.exposure_enabled.setEnabled(True)
                    self.controls_status.setText(
                        f"Applied {len(readbacks)} control(s); adaptive exposure disabled"
                    )
                    self._request_controls(force=True)
                self._update_save_profile_button()

            self._submit(f"Apply camera {slot_id} controls", apply_all, applied)

    def _restore_defaults(self) -> None:
        controls = self.control_cache[self._selected_slot()]
        if not controls:
            return
        answer = QMessageBox.question(
            self,
            "Restore camera defaults",
            "Restore every writable camera control to its driver default?",
        )
        if answer != QMessageBox.Yes:
            return
        slot_id = self._selected_slot()
        for control in controls:
            name = str(control.get("name") or "")
            default = control.get("default")
            editor = self.control_editors.get(name)
            if editor is None or not editor.isEnabled() or default is None:
                continue
            editor.blockSignals(True)
            self._set_editor_value(editor, default)
            editor.blockSignals(False)
            self.auto_control_pending[slot_id][name] = self._editor_value(editor)
        self.controls_status.setText("Restoring driver defaults...")
        self.control_apply_timer.start(50)

    @staticmethod
    def _set_editor_value(editor: QWidget, value: Any) -> None:
        if isinstance(editor, QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, QComboBox):
            index = editor.findData(value)
            if index >= 0:
                editor.setCurrentIndex(index)
        elif isinstance(editor, QSpinBox):
            editor.setValue(int(value))

    def _sync_exposure_checkbox(self) -> None:
        if self.last_status is None:
            return
        slot_id = self._selected_slot()
        pending = self.exposure_toggle_pending.get(slot_id)
        if pending is not None:
            enabled = pending
        else:
            stream = ((self.last_status.get("streams") or {}).get(slot_id) or {})
            enabled = bool(
                (stream.get("exposure") or {}).get("adaptive_exposure_enabled", False)
            )
        self.exposure_enabled.blockSignals(True)
        self.exposure_enabled.setChecked(enabled)
        self.exposure_enabled.blockSignals(False)

    def _exposure_changed(self, _state: int) -> None:
        if self.last_status is not None:
            slot_id = self._selected_slot()
            self.exposure_toggle_pending[slot_id] = self.exposure_enabled.isChecked()
            self.controls_status.setText("Pending exposure mode; applying shortly...")
            self.exposure_apply_timer.start(350)

    def _apply_exposure_mode(self) -> None:
        slot_id = self._selected_slot()
        desired = self.exposure_toggle_pending.get(slot_id)
        if desired is None:
            desired = self.exposure_enabled.isChecked()
        desired = bool(desired)
        self.exposure_toggle_pending[slot_id] = desired
        if self._selected_slot() == slot_id:
            self.exposure_enabled.setEnabled(False)

        def applied(result: dict[str, Any], slot_id=slot_id, desired=desired) -> None:
            # A newer toggle cannot normally arrive while the checkbox is
            # disabled, but do not discard it if a future caller changes the
            # selection or queues another request during IPC.
            if self.exposure_toggle_pending.get(slot_id) != desired:
                return
            self.exposure_toggle_pending[slot_id] = None
            acknowledged = bool(result.get("enabled", desired))
            if self._selected_slot() == slot_id:
                self.exposure_enabled.blockSignals(True)
                self.exposure_enabled.setChecked(acknowledged)
                self.exposure_enabled.blockSignals(False)
                self.exposure_enabled.setEnabled(True)
                mode = "enabled" if acknowledged else "disabled"
                self.controls_status.setText(f"Adaptive exposure {mode}")

        def failed(error: Exception, slot_id=slot_id, desired=desired) -> None:
            if self.exposure_toggle_pending.get(slot_id) != desired:
                return
            self.exposure_toggle_pending[slot_id] = None
            if self._selected_slot() == slot_id:
                self.exposure_enabled.setEnabled(True)
                self._sync_exposure_checkbox()
                self.controls_status.setText(f"Exposure mode failed: {error}")

        self._control(
            "camera.exposure.set_enabled",
            {"slot_id": slot_id, "enabled": desired},
            applied,
            error_callback=failed,
            label=f"Set camera {slot_id} exposure mode",
        )

    def _save_profile(self) -> None:
        slot_id = self._selected_slot()
        controls = dict(self.pending_controls[slot_id])
        if not controls:
            return

        def saved(_result: dict[str, Any]) -> None:
            self.pending_controls[slot_id].clear()
            self.controls_status.setText("Applied values saved to the startup profile")
            self._update_save_profile_button()

        self._control(
            "camera.profile.save",
            {"slot_id": slot_id, "controls": controls},
            saved,
            label=f"Save camera {slot_id} profile",
        )

    def _select_identity(self) -> None:
        items = self.identity_list.selectedItems()
        selected = bool(items)
        self.identity_name.setEnabled(selected)
        self.rename_button.setEnabled(selected)
        self.delete_button.setEnabled(selected)
        self.identity_name.setText(items[0].text() if selected else "")

    def _rename_identity(self) -> None:
        items = self.identity_list.selectedItems()
        new_label = self.identity_name.text().strip()
        if not items:
            return
        if not new_label:
            self._error("Identity name cannot be empty")
            return
        self._control(
            "identity.rename",
            {"old_label": items[0].text(), "new_label": new_label},
            label="Rename identity",
        )

    def _delete_identity(self) -> None:
        items = self.identity_list.selectedItems()
        if not items:
            return
        label = items[0].text()
        answer = QMessageBox.question(
            self,
            "Delete identity",
            f"Delete \"{label}\" from this device?\n\n"
            "The deletion is tombstoned so enrollment sync will not restore it.",
        )
        if answer == QMessageBox.Yes:
            self._control("identity.delete", {"label": label}, label="Delete identity")

    def _retry_enrollment(self) -> None:
        session_id = self.retry_session.text().strip()
        if not session_id:
            self._error("Enter the failed enrollment session ID")
            return
        self._control(
            "enrollment.retry",
            {"session_id": session_id},
            label="Retry enrollment",
        )

    def _run_service(self, action: str) -> None:
        self._submit(
            f"Engine {action}",
            lambda: (
                _service_action(action)
                if self.remote is None
                else self.remote.service_action(action)
            ),
            lambda result: self._set_engine_state(str(result["state"])),
        )

    def _refresh_room_status(self) -> None:
        if (
            self.remote is None
            or self.tabs.currentIndex() != self.room_tab_index
            or self.room_status_loading
        ):
            return
        self.room_status_loading = True
        self.room_refresh_button.setEnabled(False)
        if self.room_last_status is None:
            self.room_status_label.setText("Reading room state from Tuya…")

        def completed(status: dict[str, Any]) -> None:
            self.room_status_loading = False
            self.room_refresh_button.setEnabled(True)
            self.room_last_status = status
            self._render_room_status(status)

        def failed(error: Exception) -> None:
            self.room_status_loading = False
            self.room_refresh_button.setEnabled(True)
            self.room_status_label.setText(f"Room control unavailable: {error}")

        self._submit(
            "Room status",
            self.remote.get_room_status,
            completed,
            failed,
        )

    def _render_room_status(self, status: dict[str, Any]) -> None:
        automation = status.get("automation") or {}
        runtime_state = str(automation.get("state") or "manual control")
        remaining = automation.get("empty_seconds_remaining")
        policy = automation.get("policy") or {}
        automation_enabled = bool(policy.get("enabled", False))
        self.room_has_saved_state = bool(automation.get("has_saved_room_state", False))

        normalized_state = runtime_state.casefold()
        if not automation_enabled:
            detail = "Manual control"
            runtime_label = "Paused"
        elif normalized_state == "occupied":
            detail = "Occupied"
            runtime_label = "Running on Jetson"
        elif normalized_state == "empty countdown":
            detail = "Empty"
            runtime_label = "Running on Jetson"
        elif "paused" in normalized_state or "unavailable" in normalized_state:
            detail = runtime_state
            runtime_label = "Paused · camera unavailable"
        else:
            detail = runtime_state
            runtime_label = "Running on Jetson"
        if remaining is not None:
            minutes, seconds = divmod(int(remaining), 60)
            detail += f" · turning off in {minutes}:{seconds:02d}"
        automation_error = str(automation.get("error") or "")
        if automation_error:
            detail += f" · {automation_error}"
        if self.room_ac_dirty:
            detail += " · unsaved AC changes"
        self.room_status_label.setText(f"Online · {detail}")
        self.room_automation_runtime.setText(runtime_label)

        self.room_syncing = True
        try:
            if time.monotonic() >= self.room_pending_until:
                lights = status.get("lights") or {}
                for load, button in self.room_light_checks.items():
                    enabled = bool(lights.get(load, False))
                    button.setChecked(enabled)
                    self._set_room_toggle_text(
                        button,
                        f"{load.title()} lights",
                        enabled,
                        single_line=True,
                    )
                    button.setEnabled(True)
            if (
                time.monotonic() >= self.room_pending_until
                and not self.room_ac_dirty
            ):
                ac = status.get("ac") or {}
                self.room_ac_power.setChecked(bool(ac.get("power", False)))
                self._set_room_toggle_text(
                    self.room_ac_power,
                    "AC power",
                    self.room_ac_power.isChecked(),
                    single_line=True,
                )
                self.room_ac_temperature.setValue(int(ac.get("temperature", 23)))
                self._select_combo_data(self.room_ac_mode, str(ac.get("mode") or "cool"))
                self._select_combo_data(self.room_ac_fan, str(ac.get("fan") or "auto"))
                self.room_ac_apply.setEnabled(False)
                self.room_ac_apply.setText("Applied")

            policy_widgets = (
                self.room_automation_enabled,
                self.room_shutdown_enabled,
                self.room_empty_minutes,
                self.room_arrival_trigger,
                self.room_arrival_action,
            )
            if (
                not self.room_automation_dirty
                and not any(widget.hasFocus() for widget in policy_widgets)
            ):
                self.room_automation_enabled.setChecked(bool(policy.get("enabled", False)))
                self.room_shutdown_enabled.setChecked(
                    bool(policy.get("shutdown_when_empty", True))
                )
                self.room_empty_minutes.setValue(int(policy.get("empty_minutes", 15)))
                self._select_combo_data(
                    self.room_arrival_trigger,
                    str(policy.get("arrival_trigger") or "presence"),
                )
                self._select_combo_data(
                    self.room_arrival_action,
                    str(policy.get("arrival_action") or "none"),
                )
                self.room_automation_apply.setText("Saved")
                self.room_automation_apply.setEnabled(False)
                self.room_automation_save_state.setText("Saved on Jetson")
        finally:
            self.room_syncing = False
        self._update_arrival_hint()

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    @staticmethod
    def _set_room_toggle_text(
        button: QPushButton,
        title: str,
        enabled: bool,
        *,
        single_line: bool = False,
    ) -> None:
        separator = " · " if single_line else "\n"
        button.setText(f"{title}{separator}{'ON' if enabled else 'OFF'}")

    def _update_arrival_hint(self, *_args: Any) -> None:
        action = str(self.room_arrival_action.currentData() or "none")
        trigger = str(self.room_arrival_trigger.currentData() or "presence")
        trigger_message = {
            "presence": (
                "Uses live inside-camera occupancy. Choose this when any person in the room should count."
            ),
            "entry": (
                "Uses a confirmed doorway crossing, so it can react before the inside camera sees a face."
            ),
            "known": (
                "Only enrolled people count. Recognition can come from the inside view or identity attached to an entry."
            ),
        }[trigger]
        if action == "none":
            trigger_message = "Arrival actions are off; devices stay as they are."
        elif action == "restore" and not self.room_has_saved_state:
            trigger_message += " The first automatic empty shutdown will learn the setup to restore."
        self.room_arrival_hint.setText(trigger_message)
        self._update_room_automation_summary()

    def _update_room_automation_summary(self, *_args: Any) -> None:
        enabled = self.room_automation_enabled.isChecked()
        shutdown = self.room_shutdown_enabled.isChecked()
        minutes = self.room_empty_minutes.value()
        trigger = str(self.room_arrival_trigger.currentData() or "presence")
        action = str(self.room_arrival_action.currentData() or "none")

        available = self.remote is not None
        timeout_enabled = available and shutdown
        for widget in (
            self.room_empty_minutes,
            self.room_timeout_down,
            self.room_timeout_up,
        ):
            widget.setEnabled(timeout_enabled)
        self.room_arrival_trigger.setEnabled(available and action != "none")

        if shutdown:
            delay = "3 seconds" if minutes == 0 else f"{minutes} minute{'s' if minutes != 1 else ''}"
            empty_sentence = (
                f"After the room stays empty for {delay}, turn off both lights and the AC."
            )
        else:
            empty_sentence = "Do not change devices when the room becomes empty."

        trigger_text = {
            "presence": "anyone appears inside",
            "entry": "anyone enters through the door",
            "known": "a recognized person appears inside or enters",
        }[trigger]
        action_text = {
            "none": "Do nothing automatically when someone returns.",
            "restore": "restore the setup saved before shutdown",
            "lights": "turn both lights on and leave the AC unchanged",
            "lights_ac": "turn both lights and the AC on",
        }[action]
        arrival_sentence = (
            action_text
            if action == "none"
            else f"When {trigger_text}, {action_text}."
        )
        prefix = "ACTIVE" if enabled else "PAUSED"
        self.room_automation_summary.setText(
            f"{prefix}  ·  {empty_sentence} {arrival_sentence}"
        )

    def _mark_room_ac_dirty(self, *_args: Any) -> None:
        if self.room_syncing:
            return
        self.room_ac_dirty = True
        self._set_room_toggle_text(
            self.room_ac_power,
            "AC power",
            self.room_ac_power.isChecked(),
            single_line=True,
        )
        self.room_ac_apply.setEnabled(self.remote is not None)
        self.room_ac_apply.setText("Apply changes")
        self.room_status_label.setText("AC changes ready — press Apply")

    def _mark_room_automation_dirty(self, *_args: Any) -> None:
        if self.room_syncing:
            return
        self.room_automation_dirty = True
        self.room_automation_apply.setEnabled(self.remote is not None)
        self.room_automation_apply.setText("Save changes")
        self.room_automation_save_state.setText("Unsaved changes")
        self._update_room_automation_summary()

    def _room_light_changed(self, load: str) -> None:
        if self.room_syncing or self.remote is None:
            return
        button = self.room_light_checks[load]
        desired = button.isChecked()
        button.setText(
            f"{load.title()} lights · {'TURNING ON…' if desired else 'TURNING OFF…'}"
        )
        button.setEnabled(False)
        self.room_pending_until = time.monotonic() + 4.0

        def completed(_result: dict[str, Any]) -> None:
            self._set_room_toggle_text(
                button,
                f"{load.title()} lights",
                desired,
                single_line=True,
            )
            button.setEnabled(True)
            self.room_status_label.setText(
                f"{load.title()} lights {'on' if desired else 'off'} · confirming…"
            )
            QTimer.singleShot(3500, self._refresh_room_status)

        def failed(error: Exception) -> None:
            button.setEnabled(True)
            self.room_pending_until = 0.0
            self._error(f"Set {load} lights: {error}")
            self._refresh_room_status()

        self._submit(
            f"Set {load} lights",
            lambda: self.remote.send_room_control(
                {"target": "light", "load": load, "state": desired}
            ),
            completed,
            failed,
        )

    def _apply_room_ac(self) -> None:
        if self.remote is None:
            return
        payload = {
            "target": "ac",
            "power": self.room_ac_power.isChecked(),
            "temperature": self.room_ac_temperature.value(),
            "mode": str(self.room_ac_mode.currentData()),
            "fan": str(self.room_ac_fan.currentData()),
        }
        self.room_ac_apply.setEnabled(False)
        self.room_pending_until = time.monotonic() + 4.0

        def completed(_result: dict[str, Any]) -> None:
            self.room_ac_dirty = False
            self.room_ac_apply.setEnabled(False)
            self.room_ac_apply.setText("Applied")
            self.room_status_label.setText("AC command accepted · confirming in background…")
            QTimer.singleShot(3500, self._refresh_room_status)

        def failed(error: Exception) -> None:
            self.room_ac_apply.setEnabled(True)
            self.room_pending_until = 0.0
            self._error(f"Apply AC settings: {error}")
            self._refresh_room_status()

        self._submit(
            "Apply AC settings",
            lambda: self.remote.send_room_control(payload),
            completed,
            failed,
        )

    def _apply_room_automation(self) -> None:
        if self.remote is None:
            return
        payload = {
            "enabled": self.room_automation_enabled.isChecked(),
            "shutdown_when_empty": self.room_shutdown_enabled.isChecked(),
            "empty_minutes": self.room_empty_minutes.value(),
            "arrival_trigger": str(self.room_arrival_trigger.currentData()),
            "arrival_action": str(self.room_arrival_action.currentData()),
        }
        self.room_automation_apply.setEnabled(False)

        def completed(_result: dict[str, Any]) -> None:
            self.room_automation_dirty = False
            self.room_automation_apply.setEnabled(False)
            self.room_automation_apply.setText("Saved")
            self.room_automation_save_state.setText("Saved on Jetson")
            self.room_status_label.setText("Automation saved on Jetson")
            self._refresh_room_status()

        def failed(error: Exception) -> None:
            self.room_automation_apply.setEnabled(True)
            self._error(f"Save room automation: {error}")

        self._submit(
            "Save room automation",
            lambda: self.remote.set_room_automation(payload),
            completed,
            failed,
        )

    def _sync_preview_overlays(self, status: dict[str, Any]) -> None:
        options = ((status.get("health") or {}).get("preview_overlays") or {})
        for name, checkbox in self.preview_overlay_checks.items():
            reported = bool(options.get(name, True))
            pending = self.preview_overlay_pending.get(name)
            if pending is not None and reported == pending:
                self.preview_overlay_pending[name] = None
                pending = None
            enabled = reported if pending is None else pending
            checkbox.blockSignals(True)
            checkbox.setChecked(enabled)
            checkbox.blockSignals(False)
            checkbox.setEnabled(pending is None)

    def _preview_overlay_changed(self, name: str) -> None:
        checkbox = self.preview_overlay_checks[name]
        desired = checkbox.isChecked()
        self.preview_overlay_pending[name] = desired
        checkbox.setEnabled(False)

        def applied(result: dict[str, Any], name=name, desired=desired) -> None:
            option = bool((result.get("overlays") or {}).get(name, desired))
            self.preview_overlay_pending[name] = option
            target = self.preview_overlay_checks[name]
            target.blockSignals(True)
            target.setChecked(option)
            target.blockSignals(False)

        def failed(_error: Exception, name=name) -> None:
            self.preview_overlay_pending[name] = None
            self.preview_overlay_checks[name].setEnabled(True)
            if self.last_status is not None:
                self._sync_preview_overlays(self.last_status)

        self._control(
            "preview.overlay.set",
            {"name": name, "enabled": desired},
            applied,
            error_callback=failed,
            label=f"Set {name} overlay",
        )

    def _send_control(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.remote is not None:
            return self.remote.send_control(action, params)
        response = send_control_request(
            self.control_path,
            ControlRequest.create(action, params),
            timeout=35.0 if action.startswith("identity.") else 8.0,
        )
        if not response.ok:
            raise RuntimeError(response.error or "Control request failed")
        return response.result or {}

    def _control(
        self,
        action: str,
        params: dict[str, Any],
        callback: Callable[[dict[str, Any]], None] | None = None,
        *,
        error_callback: Callable[[Exception], None] | None = None,
        label: str | None = None,
    ) -> None:
        self._submit(
            label or action,
            lambda: self._send_control(action, params),
            callback,
            error_callback,
        )

    def _submit(
        self,
        label: str,
        operation: Callable[[], Any],
        callback: Callable[[Any], None] | None = None,
        error_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        self.tasks.append((label, self.executor.submit(operation), callback, error_callback))
        if not self.task_timer.isActive():
            self.task_timer.start(100)

    def _poll_tasks(self) -> None:
        pending: list[
            tuple[
                str,
                Future[Any],
                Callable[[Any], None] | None,
                Callable[[Exception], None] | None,
            ]
        ] = []
        for label, task, callback, error_callback in self.tasks:
            if not task.done():
                pending.append((label, task, callback, error_callback))
                continue
            try:
                result = task.result()
                if callback is not None:
                    callback(result)
            except Exception as exc:
                if error_callback is not None:
                    error_callback(exc)
                else:
                    self._error(f"{label}: {exc}")
        self.tasks = pending
        if not pending:
            self.task_timer.stop()

    def _error(self, message: str) -> None:
        QMessageBox.warning(self, "SmartCampus", str(message))

    def closeEvent(self, event: Any) -> None:
        self.preview_timer.stop()
        self.status_timer.stop()
        self.room_timer.stop()
        self.task_timer.stop()
        for reader in self.readers.values():
            reader.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        event.accept()


def run_desktop(
    *,
    ipc_dir: Path | None = None,
    remote_url: str | None = None,
    remote_token: str = "",
) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = DesktopWindow(
        ipc_dir=default_ipc_dir() if ipc_dir is None else ipc_dir,
        remote_url=remote_url,
        remote_token=remote_token,
    )
    window.showMaximized()
    return app.exec()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SmartCampus desktop UI")
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument(
        "--remote",
        help="Jetson Tailscale IP/hostname or http(s) URL; defaults to local IPC",
    )
    parser.add_argument(
        "--remote-token",
        default=os.environ.get("SMARTCAMPUS_REMOTE_TOKEN", ""),
    )
    args = parser.parse_args()
    raise SystemExit(
        run_desktop(
            ipc_dir=args.ipc_dir.expanduser().resolve(),
            remote_url=args.remote,
            remote_token=args.remote_token,
        )
    )


if __name__ == "__main__":
    main()
