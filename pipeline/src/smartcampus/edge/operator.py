from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QSizePolicy,
)

from .contracts import ControlRequest
from .control import send_control_request
from ..preview_ipc import PreviewFrame, PreviewStreamReader, default_ipc_dir, read_status


ENGINE_SERVICE = "smartcampus-engine.service"
ENGINE_STALE_SECONDS = 3.0
LCD_MIRROR_WIDTH = 600
LCD_MIRROR_HEIGHT = 1024
OPERATOR_VNC_PORT = 5901
ACTIVE_PREVIEW_INTERVAL_MS = 100
IDLE_PREVIEW_INTERVAL_MS = 1000
ACTIVE_STATUS_INTERVAL_MS = 500
IDLE_STATUS_INTERVAL_MS = 1000
VIEWER_PROBE_INTERVAL_MS = 1000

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
    min-width: 95px;
    padding: 8px 14px;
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


def _sep() -> str:
    return "<span style=\"color:#3b4f61;\">&nbsp;·&nbsp;</span>"


def _badge(
    text: str,
    *,
    color: str = "#94a3b8",
    bg: str = "#182533",
    border: str = "#24384d",
) -> str:
    return (
        f"<span style=\"background-color:{bg}; border:1px solid {border}; "
        f"border-radius:3px; padding:1px 5px; color:{color}; font-size:11px;\">{text}</span>"
    )


def _format_stage_detail(stage: dict[str, Any], *, extra: str = "") -> str:
    p50 = _number(stage.get("p50_30s"))
    p95 = _number(stage.get("p95_30s"))
    cur = _number(stage.get("current_2s"))
    base = (
        f"<span style=\"color:#718797;\">p50</span> <b style=\"color:#dce7ee;\">{p50}</b>"
        f"<span style=\"color:#3b4f61;\"> / </span>"
        f"<span style=\"color:#718797;\">p95</span> <b style=\"color:#38bdf8;\">{p95} ms</b>"
        f"{_sep()}<span style=\"color:#718797;\">cur</span> <b style=\"color:#f1f6fa;\">{cur} ms</b>"
    )
    if extra:
        return f"{base}{_sep()}{extra}"
    return base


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


def _tcp_port_has_established_client(port: int) -> bool:
    """Return whether Linux reports an established local TCP connection.

    The detached operator is visible only through x11vnc on localhost:5901.
    Polling /proc avoids spawning ``ss`` once a second just to decide whether
    rendering ten previews per second would be visible to anyone.
    """

    expected_port = f"{int(port):04X}"
    for table_path in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = table_path.read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 4 or fields[3] != "01":  # TCP_ESTABLISHED
                continue
            try:
                local_port = fields[1].rsplit(":", 1)[1].upper()
            except (IndexError, ValueError):
                continue
            if local_port == expected_port:
                return True
    return False


class OperatorWindow(QMainWindow):
    def __init__(self, *, ipc_dir: Path) -> None:
        super().__init__()
        self.ipc_dir = ipc_dir
        self.control_path = ipc_dir / "control.sock"
        self.readers = {slot: PreviewStreamReader(slot, ipc_dir=ipc_dir) for slot in ("A", "B")}
        self.sequences: dict[str, int | None] = {"A": None, "B": None}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="operator-io")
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
        self.control_cache: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
        self.control_editors: dict[str, QWidget] = {}
        self.controls_loading: set[str] = set()
        self.control_retry_at: dict[str, float] = {"A": 0.0, "B": 0.0}
        self.engine_state = "offline"
        self.latest_previews: dict[str, PreviewFrame] = {}
        self.lcd_dialog: QDialog | None = None
        self.lcd_preview_label: QLabel | None = None
        self.lcd_layout: Any | None = None
        self._lcd_render_signature: tuple[Any, ...] | None = None
        self._lcd_render_pixmap: QPixmap | None = None
        self._lcd_attendance_signature: tuple[Any, ...] | None = None
        self._lcd_attendance_canvas: np.ndarray | None = None
        self._lcd_profile_images: dict[str, np.ndarray | None] = {}
        self._lcd_profile_loader: Callable[..., dict[str, np.ndarray | None]] | None = None
        self._lcd_profile_signature: int = 0
        self._lcd_profile_checked_at = 0.0
        self.setWindowTitle("SmartCampus Operator")
        # This is the only window on the deliberately panel-free VNC desktop.
        # A minimized window otherwise leaves a black screen with no taskbar
        # affordance to restore it.
        self.setWindowFlag(Qt.WindowMinimizeButtonHint, False)
        self.resize(1600, 900)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()

        self._interactive_refresh = False
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._refresh_previews)
        self.preview_timer.start(IDLE_PREVIEW_INTERVAL_MS)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._refresh_status)
        self.status_timer.start(IDLE_STATUS_INTERVAL_MS)
        self.viewer_timer = QTimer(self)
        self.viewer_timer.timeout.connect(self._refresh_viewer_state)
        self.viewer_timer.start(VIEWER_PROBE_INTERVAL_MS)
        self.task_timer = QTimer(self)
        self.task_timer.timeout.connect(self._poll_tasks)
        self.control_apply_timer = QTimer(self)
        self.control_apply_timer.setSingleShot(True)
        self.control_apply_timer.timeout.connect(self._flush_auto_controls)
        self.exposure_apply_timer = QTimer(self)
        self.exposure_apply_timer.setSingleShot(True)
        self.exposure_apply_timer.timeout.connect(self._apply_exposure_mode)
        self._refresh_viewer_state(force=True)
        self._refresh_status()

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
        self.camera_tab_index = self.tabs.addTab(self._camera_tab(), "Camera controls")
        self.tabs.addTab(self._identity_tab(), "Enrollment")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.setMinimumWidth(520)
        service_controls = QWidget()
        service_layout = QHBoxLayout(service_controls)
        service_layout.setContentsMargins(6, 0, 0, 0)
        service_layout.setSpacing(6)
        lcd_preview = QPushButton("LCD preview")
        lcd_preview.setToolTip("Open a read-only mirror of the physical 600x1024 kiosk")
        lcd_preview.clicked.connect(self._show_lcd_preview)
        start = QPushButton("Start")
        start.setObjectName("primaryButton")
        start.clicked.connect(lambda: self._run_service("start"))
        stop = QPushButton("Stop")
        stop.setObjectName("dangerButton")
        stop.clicked.connect(lambda: self._run_service("stop"))
        restart = QPushButton("Restart")
        restart.clicked.connect(lambda: self._run_service("restart"))
        service_layout.addWidget(lcd_preview)
        service_layout.addWidget(start)
        service_layout.addWidget(stop)
        service_layout.addWidget(restart)
        self.tabs.setCornerWidget(service_controls, Qt.TopRightCorner)
        content_splitter.addWidget(preview_column)
        content_splitter.addWidget(self.tabs)
        content_splitter.setStretchFactor(0, 1)
        content_splitter.setStretchFactor(1, 2)
        content_splitter.setSizes([700, 900])
        layout.addWidget(content_splitter, 1)
        self.setCentralWidget(root)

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
                ("throughput",        "Throughput"),
                ("stage_batch_total", "End-to-End Latency"),
                ("stage_yolo",        "1 · YOLO (person detector)"),
                ("stage_pose",        "2 · Pose work (amortized/batch)"),
                ("stage_tracking",    "3 · Person tracker"),
                ("stage_crop",        "4 · Face crop & filter"),
                ("stage_adaface",     "5 · AdaFace embed (TRT)"),
                ("stage_matching",    "6 · Identity match"),
                ("stage_preview",     "7 · Preview & IPC publish"),
            ],
            value_font_size=16,
        )
        # Right: hardware status – large, readable cards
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
        outer.addWidget(self.identity_list, 1)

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

    def _refresh_viewer_state(self, *, force: bool = False) -> None:
        interactive = _tcp_port_has_established_client(OPERATOR_VNC_PORT)
        if not force and interactive == self._interactive_refresh:
            return
        self._interactive_refresh = interactive
        self.preview_timer.setInterval(
            ACTIVE_PREVIEW_INTERVAL_MS if interactive else IDLE_PREVIEW_INTERVAL_MS
        )
        self.status_timer.setInterval(
            ACTIVE_STATUS_INTERVAL_MS if interactive else IDLE_STATUS_INTERVAL_MS
        )
        if interactive:
            # A newly connected viewer should not wait for the old idle timer.
            self._refresh_previews()
            self._refresh_status()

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
        self._refresh_lcd_preview()

    def _reset_previews(self) -> None:
        self.sequences = {"A": None, "B": None}
        self.latest_previews = {}
        for reader in self.readers.values():
            reader.close()
        for label in self.preview_labels.values():
            label.clear()
            label.setText("Waiting for preview")

    def _show_lcd_preview(self) -> None:
        """Open a read-only mirror of the physical portrait kiosk display."""
        if self.lcd_layout is None:
            # Keep the normal operator startup lightweight. OpenCV and the
            # portrait renderer are loaded only when the optional mirror is
            # actually requested.
            from . import kiosk_layout
            from .profile_images import load_profile_images, profile_image_directory_signature

            self.lcd_layout = kiosk_layout
            self._lcd_profile_loader = load_profile_images
            self._lcd_profile_signature = profile_image_directory_signature()
        if self.lcd_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("SmartCampus LCD preview")
            dialog.setModal(False)
            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            label = QLabel("Waiting for kiosk preview", objectName="preview")
            label.setAlignment(Qt.AlignCenter)
            label.setFixedSize(LCD_MIRROR_WIDTH, LCD_MIRROR_HEIGHT)
            layout.addWidget(label)
            dialog.adjustSize()
            dialog.setFixedSize(dialog.sizeHint())
            self.lcd_dialog = dialog
            self.lcd_preview_label = label
        self.lcd_dialog.show()
        self.lcd_dialog.raise_()
        self.lcd_dialog.activateWindow()
        self._refresh_lcd_preview()

    def _refresh_lcd_preview(self) -> None:
        dialog = self.lcd_dialog
        label = self.lcd_preview_label
        if dialog is None or label is None or not dialog.isVisible():
            return

        status = self.last_status
        state = str((status or {}).get("state") or "offline")
        now = time.monotonic()
        if now - self._lcd_profile_checked_at >= 0.5:
            self._lcd_profile_checked_at = now
            from .profile_images import profile_image_directory_signature

            profile_signature = profile_image_directory_signature()
            if profile_signature != self._lcd_profile_signature:
                self._lcd_profile_signature = profile_signature
                self._lcd_profile_images = {}
                self._lcd_attendance_signature = None
                self._lcd_render_signature = None
        attendance_signature = self.lcd_layout.attendance_signature(status)
        signature = (
            state,
            tuple(
                self.latest_previews[slot_id].sequence
                if slot_id in self.latest_previews
                else None
                for slot_id in ("A", "B")
            ),
            self._lcd_profile_signature,
            attendance_signature,
        )
        if signature == self._lcd_render_signature and self._lcd_render_pixmap is not None:
            return

        engine_running = status is not None and state in {"starting", "running"}
        if not engine_running:
            message = "PIPELINE STARTING" if state == "starting" else "PIPELINE OFFLINE"
            canvas = self.lcd_layout.status_canvas(
                self.lcd_layout.KIOSK_WIDTH,
                self.lcd_layout.KIOSK_HEIGHT,
                message,
            )
        else:
            frames = {
                slot_id: (
                    self.latest_previews[slot_id].frame
                    if slot_id in self.latest_previews
                    else None
                )
                for slot_id in ("A", "B")
            }
            if all(frame is None for frame in frames.values()):
                canvas = self.lcd_layout.status_canvas(
                    self.lcd_layout.KIOSK_WIDTH,
                    self.lcd_layout.KIOSK_HEIGHT,
                    "WAITING FOR CAMERA FRAMES",
                )
            else:
                canvas = self.lcd_layout.portrait_canvas(
                    frames,
                    self.lcd_layout.KIOSK_WIDTH,
                    self.lcd_layout.KIOSK_HEIGHT,
                    status,
                    attendance_frame=self._lcd_attendance_frame(
                        status,
                        attendance_signature,
                    ),
                )
        self._lcd_render_pixmap = self._pixmap(canvas).scaled(
            label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self._lcd_render_signature = signature
        label.setPixmap(self._lcd_render_pixmap)

    def _lcd_attendance_frame(
        self,
        status: dict[str, Any] | None,
        signature: tuple[Any, ...],
    ) -> np.ndarray:
        if (
            self._lcd_attendance_canvas is None
            or self._lcd_attendance_signature != signature
        ):
            attendance_height = self.lcd_layout.portrait_attendance_height(
                self.lcd_layout.KIOSK_HEIGHT
            )
            if self._lcd_profile_loader is not None:
                self._lcd_profile_images = self._lcd_profile_loader(
                    self.lcd_layout.attendance_labels(status)
                )
            self._lcd_attendance_canvas = self.lcd_layout.attendance_canvas(
                self.lcd_layout.KIOSK_WIDTH,
                attendance_height,
                status,
                profile_images=self._lcd_profile_images,
            )
            self._lcd_attendance_signature = signature
        return self._lcd_attendance_canvas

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
        status = read_status(ipc_dir=self.ipc_dir, max_age_seconds=ENGINE_STALE_SECONDS)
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
            self._refresh_lcd_preview()
            return

        pid = int(status["pid"]) if status.get("pid") is not None else None
        if pid != self.engine_pid:
            self.engine_pid = pid
            self._reset_previews()
            self.control_cache = {"A": [], "B": []}
            self.control_retry_at = {"A": 0.0, "B": 0.0}
            self.exposure_toggle_pending = {"A": None, "B": None}
            self.exposure_apply_timer.stop()
            self.exposure_enabled.setEnabled(True)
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

        self._update_health(status)
        self._update_enrollment(status.get("enrollment") or {})
        self._sync_exposure_checkbox()
        self._sync_live_exposure_controls(streams)
        if not self.control_cache[self._selected_slot()]:
            self._request_controls()
        self._refresh_lcd_preview()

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
        W   = "#f1f5f9"   # bright near-white – primary hero value
        SEC = "#8fa4b4"   # muted slate-blue – secondary hero context
        DIM = "#4a5d6b"   # dark slate – separators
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

        # ─── PIPELINE ────────────────────────────────────────────────

        # Throughput
        combined = sum(
            float(((streams.get(slot) or {}).get("processed") or {}).get("current_2s") or 0)
            for slot in ("A", "B")
        )
        ratio_pct      = float(health.get("batching_ratio") or 0) * 100
        uptime         = _duration(health.get("uptime_seconds"))
        wait_p50       = _number((stages.get("batch_wait_ms") or {}).get("p50_30s"))
        ratio_part     = amber(f"{ratio_pct:.0f}% paired") if ratio_pct < 95 else sec(f"{ratio_pct:.0f}% paired")
        self._metric(
            "throughput",
            f"{v(f'{combined:.1f} FPS')}{SEP}{ratio_part}",
            f"batch wait {v(wait_p50)} ms{SEP}up {v(uptime)}",
        )

        # End-to-End vs 33.3 ms budget
        bs      = stages.get("batch_total_ms") or {}
        b_cur   = bs.get("current_2s")
        b_p50   = bs.get("p50_30s")
        b_p95   = bs.get("p95_30s")
        b_val   = b_cur if b_cur is not None else b_p50
        budget  = 33.3
        hr      = budget - float(b_val or 0) if b_val is not None else budget
        lv      = red(f"{_number(b_val)} ms") if hr < 0 else amber(f"{_number(b_val)} ms") if hr < 5 else v(f"{_number(b_val)} ms")
        hr_span = red(f"{hr:.1f} ms OVER") if hr < 0 else amber(f"+{hr:.1f} ms") if hr < 5 else sec(f"+{hr:.1f} ms")
        self._metric(
            "stage_batch_total",
            f"{lv}{SEP}{hr_span}",
            f"p50 {v(_number(b_p50))} ms{SEP}p95 {v(_number(b_p95))} ms{SEP}budget 33.3 ms",
        )

        # 1 · YOLO. The top-down stack runs detection only on scheduled
        # batches, so yolo_ms contains zero-valued skipped batches. Keep that
        # series for amortized pipeline accounting, but never present it as the
        # latency of one detector invocation.
        ys       = stages.get("yolo_ms") or {}
        y_calls  = stages.get("yolo_call_ms") or {}
        y_call   = y_calls.get("current_2s")
        if y_call is None:
            y_call = y_calls.get("p50_30s")
        y_amort  = ys.get("current_2s")
        det      = (stages.get("detection_count") or {}).get("current_2s")
        pre      = _number((stages.get("yolo_preprocess_ms")  or {}).get("current_2s"))
        trt      = _number((stages.get("yolo_inference_ms")   or {}).get("current_2s"))
        post     = _number((stages.get("yolo_postprocess_ms") or {}).get("current_2s"))
        self._metric(
            "stage_yolo",
            f"{v(_number(y_call))} ms/detect{SEP}{sec(f'{_number(det, decimals=1)} det/batch')}",
            f"amortized {v(_number(y_amort))} ms/batch · pre {v(pre)} · TRT {v(trt)} · post {v(post)} ms",
        )

        # 2 · Pose decode
        ps    = stages.get("pose_decode_ms") or {}
        p_cur = ps.get("current_2s")
        p_val = p_cur if p_cur is not None else ps.get("p50_30s")
        self._metric(
            "stage_pose",
            f"{v(_number(p_val))} ms",
            f"p50 {v(_number(ps.get('p50_30s')))} ms{SEP}p95 {v(_number(ps.get('p95_30s')))} ms",
        )

        # 3 · Person tracker
        ts    = stages.get("tracking_ms") or {}
        t_cur = ts.get("current_2s")
        t_val = t_cur if t_cur is not None else ts.get("p50_30s")
        act   = _number((stages.get("tracker_active_count") or {}).get("current_2s"), decimals=0)
        lost  = _number((stages.get("tracker_lost_count")   or {}).get("current_2s"), decimals=0)
        lost_str = f" · {lost} lost" if float(lost or 0) > 0 else ""
        self._metric(
            "stage_tracking",
            f"{v(_number(t_val))} ms{SEP}{sec(f'{act} active{lost_str}')}",
            f"p50 {v(_number(ts.get('p50_30s')))} ms{SEP}p95 {v(_number(ts.get('p95_30s')))} ms",
        )

        # 4 · Face crop & filter
        pose_attempts = 0
        pose_accepted = 0
        for slot in ("A", "B"):
            fp = (streams.get(slot) or {}).get("face_path") or {}
            pose_attempts += int(fp.get("pose_attempts") or 0)
            pose_accepted += int(fp.get("pose_accepted") or 0)
        crop_cur = stream_cur("face_candidate_ms")
        qual_cur = stream_cur("quality_ms")
        crop_total = crop_cur + qual_cur
        self._metric(
            "stage_crop",
            f"{v(f'{crop_total:.1f}')} ms{SEP}{sec(f'{pose_accepted} faces passed')}",
            f"crop {v(f'{crop_cur:.1f}')} ms{SEP}quality gate {v(f'{qual_cur:.1f}')} ms{SEP}{v(str(pose_attempts))} attempted",
        )

        # 5 · AdaFace embed
        ada_cur = stream_cur("adaface_ms")
        ada_p50 = max(
            float((((streams.get(s) or {}).get("stages") or {}).get("adaface_ms") or {}).get("p50_30s") or 0)
            for s in ("A", "B")
        )
        self._metric(
            "stage_adaface",
            f"{v(f'{ada_cur:.1f}')} ms",
            f"p50 {v(f'{ada_p50:.1f}')} ms{SEP}TensorRT FP16 (IR-101)",
        )

        # 6 · Identity match
        match_cur   = stream_cur("matching_ms")
        enrollment  = status.get("enrollment") or {}
        id_count    = int(enrollment.get("identity_count") or 0)
        passage     = status.get("passage") or {}
        psg_pend    = passage.get("pending", 0)
        psg_str     = f"{SEP}passage {v(f'{psg_pend} pending')}" if passage.get("enabled") and psg_pend else ""
        self._metric(
            "stage_matching",
            f"{v(f'{match_cur:.1f}')} ms{SEP}{sec(f'{id_count} IDs enrolled')}",
            f"cosine similarity matching{psg_str}",
        )

        # 7 · Preview & IPC publish
        exp_cur  = stream_cur("exposure_ms")
        prev_cur = float((stages.get("preview_ms") or {}).get("current_2s") or 0)
        prev_total = exp_cur + prev_cur
        self._metric(
            "stage_preview",
            f"{v(f'{prev_total:.1f}')} ms",
            f"exposure {v(f'{exp_cur:.1f}')} ms{SEP}preview IPC {v(f'{prev_cur:.1f}')} ms",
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
        self._metric(
            "jetson_uptime",
            f"{st_part}{SEP}{rs_part}",
            f"up {v(uptime)}{SEP}PID {v(str(status.get('pid', '--')))}{SEP}{err_part}",
        )

        # Memory – alarm only when pressure != normal
        mem_free   = _mib(health.get("memory_available_bytes"))
        mem_total  = _mib(health.get("memory_total_bytes"))
        mem_used   = _mib(health.get("memory_used_bytes"))
        pressure   = str(health.get("memory_pressure", "unknown"))
        mem_pct    = f"{mem_used / mem_total * 100:.0f}%" if mem_used and mem_total else "--"
        rss        = _mib(health.get("process_rss_bytes"))
        cuda_alloc = _mib(health.get("pytorch_cuda_allocated_bytes"))
        cuda_peak  = _mib(health.get("pytorch_cuda_peak_reserved_bytes"))
        pres_part  = red(pressure.upper()) if pressure != "normal" else sec(pressure.upper())
        mem_pct_span = sec(f"({mem_pct} used)")
        self._metric(
            "jetson_memory",
            f"{v(_number(mem_free, decimals=0))} MiB free{SEP}{pres_part} {mem_pct_span}",
            f"used {v(_number(mem_used, decimals=0))} / {v(_number(mem_total, decimals=0))} MiB"
            f"{SEP}RSS {v(_number(rss, decimals=0))} MiB"
            f"{SEP}CUDA {v(_number(cuda_alloc, decimals=0))}/{v(_number(cuda_peak, decimals=0))} MiB",
        )

        # Thermals – amber > 65 °C, red > 72 °C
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

        # Clocks & throttle – OC3 shown as plain info, no alarm colouring
        gpu_clock  = health.get("gpu_clock_hz")
        oc3_raw    = health.get("oc3_count", "--")
        swap_used  = _mib(health.get("swap_used_bytes"))
        swap_total = _mib(health.get("swap_total_bytes"))
        swap_pct   = f"{swap_used / swap_total * 100:.0f}%" if swap_used and swap_total else "0%"
        self._metric(
            "jetson_clock",
            f"{v(_number(float(gpu_clock) / 1_000_000 if gpu_clock else None, decimals=0))} MHz{SEP}{sec(f'OC3 {oc3_raw}')}",
            f"swap {v(_number(swap_used, decimals=0))} / {v(_number(swap_total, decimals=0))} MiB ({swap_pct} used)",
        )




    def _update_enrollment(self, enrollment: dict[str, Any]) -> None:
        count = int(enrollment.get("identity_count") or 0)
        result = str(enrollment.get("last_result") or enrollment.get("state") or "unknown")
        self.enrollment_state.setText(f"Sync {result} | {count} identities")
        labels = [str(value) for value in enrollment.get("identities") or []]
        existing = [self.identity_list.item(index).text() for index in range(self.identity_list.count())]
        if labels != existing:
            selected = self.identity_name.text() if self.identity_list.selectedItems() else None
            self.identity_list.clear()
            self.identity_list.addItems(labels)
            if selected in labels:
                matches = self.identity_list.findItems(selected, Qt.MatchExactly)
                if matches:
                    self.identity_list.setCurrentItem(matches[0])

    def _metric(self, key: str, value: str, detail: str) -> None:
        value_label, detail_label = self.metrics[key]
        value_label.setText(value)
        detail_label.setText(detail)

    def _tab_changed(self, index: int) -> None:
        if index == self.camera_tab_index:
            self._request_controls()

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
                hint_text = f"{minimum}–{maximum} · default {default}"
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
            f"Delete “{label}” from this device?\n\n"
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
            lambda: _service_action(action),
            lambda result: self._set_engine_state(str(result["state"])),
        )

    def _send_control(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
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

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and self.isMinimized():
            QTimer.singleShot(0, self._restore_from_minimize)

    def _restore_from_minimize(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event: Any) -> None:
        self.preview_timer.stop()
        self.status_timer.stop()
        self.viewer_timer.stop()
        self.task_timer.stop()
        for reader in self.readers.values():
            reader.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        event.accept()


def run_operator(*, ipc_dir: Path | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = OperatorWindow(ipc_dir=default_ipc_dir() if ipc_dir is None else ipc_dir)
    window.showMaximized()
    return app.exec()
