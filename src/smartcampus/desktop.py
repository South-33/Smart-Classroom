from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import cv2

from .backends import backend_id_for_name
from .camera_selection import default_camera_indices as _default_camera_indices
from .camera_selection import is_arducam_camera as _is_arducam_camera
from .config import default_app_config, default_config_payload
from .hosted_enrollment import HostedEnrollmentPuller, hosted_enrollment_puller_from_env
from .jetson_performance import JetsonPerformanceLease
from .logging_config import configure_application_logging, preload_onnxruntime
from .preview_ipc import PreviewStreamReader, default_ipc_dir, read_status
from .jobs import CURRENT_METRIC_WINDOW_SECONDS, ROLLING_METRIC_WINDOW_SECONDS
from .runtime import SmartCampusRuntime


logger = logging.getLogger(__name__)

try:  # pragma: no cover - exercised manually when PySide6 is installed
    from PySide6.QtCore import QObject, QRect, Qt, QTimer, Signal
    from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPixmap, QTransform
    from PySide6.QtWidgets import (
        QApplication,
        QBoxLayout,
        QButtonGroup,
        QComboBox,
        QCheckBox,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHeaderView,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QSplitter,
        QStatusBar,
        QStyle,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
except ImportError:  # pragma: no cover - import guard only
    QApplication = None
    QWidget = object
    QMainWindow = object


def _bool_to_index(value: bool | None) -> int:
    if value is True:
        return 1
    if value is False:
        return 2
    return 0


def _index_to_bool(index: int) -> bool | None:
    if index == 1:
        return True
    if index == 2:
        return False
    return None


PREVIEW_FRESHNESS_WINDOW_MS = 10_000.0
PREVIEW_CURRENT_WINDOW_MS = 2_000.0
AUTO_DISPLAY_TOTAL_FPS = 30.0
TERMINAL_JOB_STATUSES = {"completed", "failed", "stopped"}
DIAGNOSTIC_HISTORY_SECONDS = 30.0
ROOT_DIR = Path(__file__).resolve().parents[2]
JETSON_RUNTIME_CONFIG = ROOT_DIR / ".codex" / "jetson_runtime_config.json"
SMARTCAMPUS_CONFIG_ENV = "SMARTCAMPUS_CONFIG"
EXTERNAL_ENGINE_STALE_SECONDS = 2.0


def _fullscreen_layout_direction(
    mode: str,
    *,
    width: int,
    height: int,
    feed_count: int,
) -> str:
    if feed_count <= 1:
        return "horizontal"
    normalized = str(mode).strip().lower()
    if normalized == "vertical":
        return "vertical"
    if normalized == "horizontal":
        return "horizontal"
    return "horizontal" if max(1, width) >= max(1, height) * 1.25 else "vertical"


def _fps_from_timestamp_window(timestamps_ms: deque[float], current_timestamp_ms: float, window_ms: float) -> float | None:
    cutoff_ms = current_timestamp_ms - window_ms
    values = [timestamp for timestamp in timestamps_ms if timestamp >= cutoff_ms]
    if len(values) < 2:
        return None
    elapsed_ms = values[-1] - values[0]
    if elapsed_ms <= 0.0:
        return None
    return (len(values) - 1) * 1000.0 / elapsed_ms


class _PreviewFreshnessMonitor:
    def __init__(self) -> None:
        self.previous_frame_sequence: int | None = None
        self.previous_sample: np.ndarray | None = None
        self.total_frames = 0
        self.unique_frames = 0
        self.repeated_frames = 0
        self.current_repeat_run = 0
        self.max_repeat_run = 0
        self.recent_frame_timestamps_ms: deque[float] = deque()
        self.recent_unique_timestamps_ms: deque[float] = deque()

    def update(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        *,
        frame_sequence: int | None = None,
    ) -> dict[str, float | int | None]:
        self.recent_frame_timestamps_ms.append(timestamp_ms)
        cutoff_ms = timestamp_ms - PREVIEW_FRESHNESS_WINDOW_MS
        while self.recent_frame_timestamps_ms and self.recent_frame_timestamps_ms[0] < cutoff_ms:
            self.recent_frame_timestamps_ms.popleft()

        sample = frame[::16, ::16, 1]
        if frame_sequence is not None and self.previous_frame_sequence is not None:
            repeated = int(frame_sequence) == int(self.previous_frame_sequence)
        else:
            repeated = self.previous_sample is not None and np.array_equal(sample, self.previous_sample)
        self.total_frames += 1

        if repeated:
            self.repeated_frames += 1
            self.current_repeat_run += 1
            self.max_repeat_run = max(self.max_repeat_run, self.current_repeat_run)
        else:
            self.unique_frames += 1
            self.current_repeat_run = 0
            self.recent_unique_timestamps_ms.append(timestamp_ms)

        while self.recent_unique_timestamps_ms and self.recent_unique_timestamps_ms[0] < cutoff_ms:
            self.recent_unique_timestamps_ms.popleft()

        self.previous_sample = np.array(sample, copy=True)
        self.previous_frame_sequence = None if frame_sequence is None else int(frame_sequence)

        current_delivered_fps = _fps_from_timestamp_window(
            self.recent_frame_timestamps_ms,
            timestamp_ms,
            PREVIEW_CURRENT_WINDOW_MS,
        )
        delivered_fps = _fps_from_timestamp_window(
            self.recent_frame_timestamps_ms,
            timestamp_ms,
            PREVIEW_FRESHNESS_WINDOW_MS,
        )
        current_unique_fps = _fps_from_timestamp_window(
            self.recent_unique_timestamps_ms,
            timestamp_ms,
            PREVIEW_CURRENT_WINDOW_MS,
        )
        unique_fps = _fps_from_timestamp_window(
            self.recent_unique_timestamps_ms,
            timestamp_ms,
            PREVIEW_FRESHNESS_WINDOW_MS,
        )

        repeat_ratio = (self.repeated_frames / self.total_frames) if self.total_frames else None
        return {
            "is_repeated": bool(repeated),
            "current_delivered_fps": None if current_delivered_fps is None else round(float(current_delivered_fps), 2),
            "delivered_fps": None if delivered_fps is None else round(float(delivered_fps), 2),
            "current_unique_fps": None if current_unique_fps is None else round(float(current_unique_fps), 2),
            "unique_fps": None if unique_fps is None else round(float(unique_fps), 2),
            "repeated_frames": int(self.repeated_frames),
            "repeat_ratio": None if repeat_ratio is None else round(float(repeat_ratio), 4),
            "max_repeat_run": int(self.max_repeat_run),
        }


class _FloatSlider(QWidget):  # pragma: no cover - exercised in manual desktop runs
    def __init__(self, label: str, *, minimum: float, maximum: float, step: float, initial: float, decimals: int = 2) -> None:
        super().__init__()
        self.minimum = minimum
        self.maximum = maximum
        self.step = step
        self.decimals = decimals
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        self.label_widget = QLabel(label)
        self.value_widget = QLabel()
        self.value_widget.setObjectName("metricValue")
        head.addWidget(self.label_widget)
        head.addStretch(1)
        head.addWidget(self.value_widget)
        layout.addLayout(head)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(int(round((maximum - minimum) / step)))
        self.slider.valueChanged.connect(self._sync_label)
        layout.addWidget(self.slider)
        self.set_value(initial)

    def _sync_label(self) -> None:
        self.value_widget.setText(f"{self.value():.{self.decimals}f}")

    def value(self) -> float:
        return self.minimum + (self.slider.value() * self.step)

    def set_value(self, value: float) -> None:
        bounded = min(self.maximum, max(self.minimum, value))
        self.slider.setValue(int(round((bounded - self.minimum) / self.step)))
        self._sync_label()


class _IntSlider(_FloatSlider):  # pragma: no cover - exercised in manual desktop runs
    def __init__(self, label: str, *, minimum: int, maximum: int, step: int, initial: int) -> None:
        super().__init__(label, minimum=float(minimum), maximum=float(maximum), step=float(step), initial=float(initial), decimals=0)

    def value(self) -> int:
        return int(round(super().value()))

    def set_value(self, value: int) -> None:
        super().set_value(float(value))


class _VideoStageLabel(QLabel):  # pragma: no cover - exercised in manual desktop runs
    overlay_clicked = Signal()
    double_clicked = Signal()

    def __init__(self, text: str = "", scaling_mode: str = "fit") -> None:
        super().__init__(text)
        self._frame_image: QImage | None = None
        self._overlay_lines: list[str] = []
        self._overlay_rect = QRect()
        self._scaling_mode = scaling_mode

    def setScalingMode(self, mode: str) -> None:  # noqa: N802 - Qt API
        if mode in {"fit", "cover"}:
            self._scaling_mode = mode
            self.update()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._frame_image = None
        super().setText(text)

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802 - Qt API
        self._frame_image = None
        super().setPixmap(pixmap)

    def setFrameImage(self, image: QImage) -> None:  # noqa: N802 - Qt API
        was_showing_frame = self._frame_image is not None
        self._frame_image = image
        if not was_showing_frame:
            if self.text():
                super().setText("")
            super().setPixmap(QPixmap())
        self.update()

    def setOverlayLines(self, lines: list[str]) -> None:  # noqa: N802 - Qt API
        self._overlay_lines = list(lines)
        self.setCursor(Qt.CursorShape.PointingHandCursor if self._overlay_lines else Qt.CursorShape.ArrowCursor)
        self.setToolTip("Clear displayed doorway events" if self._overlay_lines else "")
        self.update()

    def frameImage(self) -> QImage | None:  # noqa: N802 - Qt API
        return self._frame_image

    def overlayLines(self) -> list[str]:  # noqa: N802 - Qt API
        return list(self._overlay_lines)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self._overlay_rect.isNull()
            and self._overlay_rect.contains(event.position().toPoint())
        ):
            self.overlay_clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(event)
        self._overlay_rect = QRect()
        if self._frame_image is None or self._frame_image.isNull():
            return
        image_width = self._frame_image.width()
        image_height = self._frame_image.height()
        if image_width <= 0 or image_height <= 0:
            return
        if self._scaling_mode == "cover":
            scale = max(float(self.width()) / float(image_width), float(self.height()) / float(image_height))
        else:
            scale = min(float(self.width()) / float(image_width), float(self.height()) / float(image_height))
        target_width = max(1, int(round(float(image_width) * scale)))
        target_height = max(1, int(round(float(image_height) * scale)))
        x = (self.width() - target_width) // 2
        y = (self.height() - target_height) // 2
        target = QRect(x, y, target_width, target_height)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(target, self._frame_image, self._frame_image.rect())
        if self._overlay_lines:
            self._draw_overlay(painter, target)

    def _draw_overlay(self, painter: QPainter, target: QRect) -> None:
        visible_lines = self._overlay_lines[:4]
        if not visible_lines:
            return
        font = painter.font()
        font.setFamily("Consolas")
        font.setPointSize(max(8, min(12, int(round(target.height() / 48)))))
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        pad_x = 10
        pad_y = 8
        gap = 4
        text_width = max(metrics.horizontalAdvance(line) for line in visible_lines)
        line_height = metrics.height()
        visible_rect = target.intersected(self.rect())
        box_width = min(visible_rect.width() - 16, text_width + (pad_x * 2))
        box_height = (line_height * len(visible_lines)) + (gap * (len(visible_lines) - 1)) + (pad_y * 2)
        box_x = visible_rect.right() - box_width - 14
        box_y = visible_rect.bottom() - box_height - 14
        box = QRect(box_x, box_y, box_width, box_height)
        self._overlay_rect = box
        painter.fillRect(box, QColor(3, 10, 8, 210))
        painter.setPen(QColor(78, 216, 152))
        painter.drawRect(box)
        painter.setPen(QColor(232, 246, 240))
        y = box_y + pad_y + metrics.ascent()
        for line in visible_lines:
            painter.drawText(box_x + pad_x, y, line)
            y += line_height + gap


class _FullscreenToolbar(QWidget):  # pragma: no cover - manual desktop surface
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("fullscreenToolbar")
        # The deployment display is touch-first. Hover-only controls require a
        # confusing wake-up tap, so keep this small overlay directly usable.
        self.setStyleSheet(
            "background: rgba(6, 10, 13, 185); border-bottom: 1px solid #1a2830;"
        )

    def add_button(self, button: QWidget) -> None:
        button.setVisible(True)


class _FullscreenStageWindow(QMainWindow):  # pragma: no cover - manual desktop surface
    closed = Signal()
    layout_mode_changed = Signal(str)
    rotate_requested = Signal()

    def __init__(self, slot_ids: list[str], *, layout_mode: str = "auto") -> None:
        super().__init__()
        self.setWindowTitle("SmartCampus Camera View")
        self.slot_ids = list(slot_ids)
        self.layout_mode = layout_mode if layout_mode in {"auto", "horizontal", "vertical"} else "auto"

        container = QWidget()
        root_layout = QVBoxLayout(container)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.toolbar = _FullscreenToolbar(container)
        toolbar_layout = QHBoxLayout(self.toolbar)
        toolbar_layout.setContentsMargins(10, 6, 8, 6)
        toolbar_layout.setSpacing(6)
        toolbar_layout.addStretch(1)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QPushButton] = {}
        if len(self.slot_ids) > 1:
            for mode, label, tooltip in (
                ("auto", "AUTO", "Choose layout from the display shape"),
                ("horizontal", "SIDE", "Show feeds side by side"),
                ("vertical", "STACK", "Stack feeds vertically"),
            ):
                button = QPushButton(label)
                button.setCheckable(True)
                button.setChecked(mode == self.layout_mode)
                button.setToolTip(tooltip)
                button.setFixedHeight(30)
                button.clicked.connect(
                    lambda checked=False, selected_mode=mode: checked and self.setLayoutMode(selected_mode)
                )
                self.mode_group.addButton(button)
                self.mode_buttons[mode] = button
                toolbar_layout.addWidget(button)
                self.toolbar.add_button(button)
        rotate_button = QPushButton("ROTATE")
        rotate_button.setToolTip("Rotate every camera feed 90 degrees clockwise")
        rotate_button.setFixedHeight(30)
        rotate_button.clicked.connect(self.rotate_requested.emit)
        toolbar_layout.addWidget(rotate_button)
        self.toolbar.add_button(rotate_button)
        close_button = QPushButton()
        close_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarNormalButton))
        close_button.setToolTip("Exit fullscreen")
        close_button.setFixedSize(34, 30)
        close_button.clicked.connect(self.close)
        toolbar_layout.addWidget(close_button)
        self.toolbar.add_button(close_button)
        self.toolbar.setVisible(True)

        self.stage_host = QWidget()
        self.stage_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight, self.stage_host)
        self.stage_layout.setContentsMargins(0, 0, 0, 0)
        self.stage_layout.setSpacing(2)
        self.labels: dict[str, _VideoStageLabel] = {}
        for slot_id in slot_ids:
            label = _VideoStageLabel(f"CAMERA {slot_id}", scaling_mode="fit")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(0, 0)
            label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            label.setStyleSheet("background: #000; color: #4a6878; border: none;")
            label.double_clicked.connect(self.close)
            self.stage_layout.addWidget(label, 1)
            self.labels[slot_id] = label
        root_layout.addWidget(self.stage_host, 1)
        self.setCentralWidget(container)
        self.setStyleSheet(
            "#fullscreenToolbar QPushButton { min-width: 58px; padding: 3px 10px; color: #94a6ae; "
            "background: #0c1317; border: 1px solid #263238; }"
            "#fullscreenToolbar QPushButton:checked { color: #dff7ea; background: #123127; "
            "border-color: #43b77d; }"
        )
        self._apply_layout_direction()

    def setLayoutMode(self, mode: str) -> None:  # noqa: N802 - Qt API
        normalized = mode if mode in {"auto", "horizontal", "vertical"} else "auto"
        if normalized == self.layout_mode:
            return
        self.layout_mode = normalized
        if normalized in self.mode_buttons:
            self.mode_buttons[normalized].setChecked(True)
        self._apply_layout_direction()
        self.layout_mode_changed.emit(normalized)

    def _apply_layout_direction(self) -> None:
        direction = _fullscreen_layout_direction(
            self.layout_mode,
            width=self.width(),
            height=self.height(),
            feed_count=len(self.slot_ids),
        )
        qt_direction = (
            QBoxLayout.Direction.TopToBottom
            if direction == "vertical"
            else QBoxLayout.Direction.LeftToRight
        )
        if self.stage_layout.direction() != qt_direction:
            self.stage_layout.setDirection(qt_direction)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.toolbar.setGeometry(0, 0, self.width(), 45)
        self.toolbar.raise_()
        if self.layout_mode == "auto":
            self._apply_layout_direction()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() in {Qt.Key.Key_Escape, Qt.Key.Key_F11}:
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.closed.emit()
        super().closeEvent(event)


class _CameraControlsNotifier(QObject):  # pragma: no cover - exercised in manual desktop runs
    values_ready = Signal(dict)


def _set_table_item(table: QTableWidget, row: int, column: int, value: Any) -> None:
    table.setItem(row, column, QTableWidgetItem("" if value is None else str(value)))


def _choose_file(parent: QWidget, *, caption: str, filter_text: str) -> str | None:
    path, _selected = QFileDialog.getOpenFileName(parent, caption, "", filter_text)
    return path or None


def _choose_save_file(parent: QWidget, *, caption: str, filter_text: str, default_name: str) -> str | None:
    path, _selected = QFileDialog.getSaveFileName(parent, caption, default_name, filter_text)
    return path or None


def build_run_config_from_preset(
    preset_config: dict,
    *,
    base_config: dict | None = None,
    person_confidence: float,
    hold_threshold: float,
    match_threshold: float,
    match_margin: float,
    min_face_size: int,
    face_check_interval: int,
    use_enrollment_memory: bool = True,
) -> dict:
    base = dict(base_config or {})
    base_model = dict(base.get("model") or {})
    model = {
        **base_model,
        **dict(preset_config.get("model") or {}),
        "person_confidence": round(person_confidence, 2),
    }
    # Presets choose the model family; deployment config chooses optimized artifacts and input sizes.
    for key in ("yolo_model", "face_det_size", "face_providers"):
        if key in base_model:
            model[key] = base_model[key]
    return {
        "model": model,
        "doorway": {
            **dict(base.get("doorway") or {}),
            **dict(preset_config.get("doorway") or {}),
        },
        "face": {
            **dict(base.get("face") or {}),
            **dict(preset_config.get("face") or {}),
            "hold_threshold": round(hold_threshold, 2),
            "match_threshold": round(match_threshold, 2),
            "match_margin": round(match_margin, 2),
            "use_enrollment_memory": bool(use_enrollment_memory),
            "min_face_size": int(min_face_size),
            "face_check_interval": int(face_check_interval),
        },
        "camera": dict(base.get("camera") or {}),
        "liveness": dict(base.get("liveness") or {}),
    }


def format_enrollment_session_summary(session: dict | None, fallback_text: str) -> str:
    if session is None:
        return fallback_text
    parts = [
        str(session.get("status") or "unknown"),
        f"{int(session.get('accepted_count') or 0)}/{int(session.get('target_count') or 0)}",
    ]
    instruction = session.get("instruction")
    if instruction:
        parts.append(str(instruction))
    rejection = session.get("latest_rejection_reason")
    if rejection:
        parts.append(str(rejection))
    return " | ".join(parts)


def format_metric_value(value: Any, *, decimals: int = 2, suffix: str = "") -> str:
    if value is None:
        return "--"
    try:
        return f"{float(value):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "--"


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def format_metric_trend(values: list[float], *, decimals: int = 1, suffix: str = "") -> str:
    if not values:
        return "--"
    clean = [value for value in values if np.isfinite(value)]
    if not clean:
        return "--"
    recent = clean[-1]
    average = sum(clean) / len(clean)
    return (
        f"now {recent:.{decimals}f}{suffix}  "
        f"avg {average:.{decimals}f}{suffix}  "
        f"min {min(clean):.{decimals}f}{suffix}  "
        f"max {max(clean):.{decimals}f}{suffix}  "
        f"n {len(clean)}"
    )


def format_work_split_parts(detect_ms: Any, face_ms: Any, render_ms: Any, other_ms: Any) -> tuple[str, str, str, str]:
    def _part(label: str, value: Any) -> str:
        if value is None:
            return f"{label} --"
        return f"{label} {float(value):.1f}"

    return (
        _part("det", detect_ms),
        _part("face", face_ms),
        _part("post", render_ms),
        _part("other", other_ms),
    )


def fit_frame_to_size(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    if frame is None or frame.size == 0 or target_width <= 0 or target_height <= 0:
        return frame
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return frame
    scale = min(float(target_width) / float(width), float(target_height) / float(height), 1.0)
    if scale >= 1.0:
        return frame
    resized_width = max(1, int(round(float(width) * scale)))
    resized_height = max(1, int(round(float(height) * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, (resized_width, resized_height), interpolation=interpolation)


def _make_worksplit_value_label() -> QLabel:
    label = QLabel("--")
    label.setObjectName("metricValue")
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return label


class DesktopWindow(QMainWindow):  # pragma: no cover - exercised in manual desktop runs
    CAMERA_SLOT_IDS = ("A", "B")
    ALL_STREAMS_FOCUS = "ALL"

    def __init__(
        self,
        runtime: SmartCampusRuntime,
        *,
        hosted_enrollment_puller: HostedEnrollmentPuller | None = None,
        terminal_mode: bool = False,
        external_engine_mode: bool = False,
        ipc_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.hosted_enrollment_puller = hosted_enrollment_puller
        self.terminal_mode = bool(terminal_mode)
        self.external_engine_mode = bool(external_engine_mode) or self._has_systemd_engine()
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.external_preview_readers = {
            slot_id: PreviewStreamReader(slot_id, ipc_dir=self.ipc_dir)
            for slot_id in self.CAMERA_SLOT_IDS
        }
        self.external_preview_sequences = {slot_id: -1 for slot_id in self.CAMERA_SLOT_IDS}
        self.external_engine_status: dict[str, Any] | None = None
        self._external_engine_transition: str | None = None
        self._external_engine_transition_started: float = 0.0
        self._last_external_status_read = 0.0
        self._external_status_read_interval = 0.25
        self.presets: list[dict] = []
        self.events: list[dict] = []
        self.suites: list[dict] = []
        self.tracks: list[dict] = []
        self.frame_history: list[dict] = []
        self.frame_cache: dict[int, bytes] = {}
        self.current_job_id: str | None = None
        self.stopping_job_id: str | None = None
        self.current_job_payload: dict | None = None
        self.active_camera_job_ids: dict[str, str] = {}
        self.stopping_camera_job_ids: dict[str, str] = {}
        self.camera_job_payloads: dict[str, dict] = {}
        self.focused_stream_slot = self.ALL_STREAMS_FOCUS
        self._fullscreen_stage_window: _FullscreenStageWindow | None = None
        self._fullscreen_layout_mode = "auto"
        self._display_rotation_quadrants = 0
        self._last_focusable_stream_count = 0
        self.current_frame_index = 0
        self.current_video_path: str | None = None
        self.current_camera_devices: list[dict] = []
        self.preview_active = False
        self.preview_metrics_by_slot: dict[str, dict[str, float | int | str | None]] = {
            slot_id: {} for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_frame_times_by_slot: dict[str, list[float]] = {
            slot_id: [] for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_last_render_time_by_slot: dict[str, float | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_last_text_update_time_by_slot: dict[str, float | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_payloads_by_slot: dict[str, dict | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_errors_by_slot: dict[str, str | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_last_seen_sequence_by_slot: dict[str, int | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.live_last_seen_stage_frame_index_by_slot: dict[str, int | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.live_last_render_time_by_slot: dict[str, float | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_freshness_by_slot: dict[str, _PreviewFreshnessMonitor] = {
            slot_id: _PreviewFreshnessMonitor() for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_workers_by_slot: dict[str, dict[str, Any]] = {}
        self.preview_slots_by_camera_index: dict[int, tuple[str, ...]] = {}
        self.preview_camera_index_by_slot: dict[str, int | None] = {
            slot_id: None for slot_id in self.CAMERA_SLOT_IDS
        }
        self.preview_state_lock = threading.RLock()
        self.camera_slot_combos: dict[str, QComboBox] = {}
        self.camera_slot_hints: dict[str, QLabel] = {}
        self.camera_control_combo: QComboBox | None = None
        self.camera_controls_layout: QVBoxLayout | None = None
        self.camera_controls_status: QLabel | None = None
        self.camera_control_editors: dict[str, QWidget] = {}
        self._loading_camera_controls = False
        self._camera_controls_poll_active = False
        self.camera_controls_notifier = _CameraControlsNotifier()
        self.camera_controls_notifier.values_ready.connect(self._apply_polled_camera_control_values)
        self.stage_cards: dict[str, QWidget] = {}
        self.stage_labels: dict[str, QLabel] = {}
        self.stage_meta_labels: dict[str, QLabel] = {}
        self.display_fps_cap: int | None = None
        self.ui_refresh_frames = 0
        self.last_selected_case_id: str | None = None
        self.diagnostic_history: deque[tuple[float, dict[str, float]]] = deque()
        self.diagnostic_history_key: str | None = None
        self._last_identity_profile_refresh = 0.0
        self._identity_profile_refresh_interval = 2.0
        self._last_benchmark_refresh = 0.0
        self._benchmark_refresh_interval = 2.0
        self._current_doorway_events: list[dict] = []
        self._current_reconciled_entry_events: list[dict] = []
        self._current_passage_decision: dict | None = None
        self._current_entry_shadow_confirmation: dict | None = None
        self._current_confirmed_inside_labels: list[str] = []
        self._dismissed_doorway_event_keys: set[tuple[object, ...]] = set()
        self._dismissed_passage_decision_keys: set[tuple[int, int]] = set()

        self.setWindowTitle("SmartCampus Desktop Harness")
        self.resize(1680, 980)
        self._build_ui()
        self._apply_style()
        self._create_menu()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(50)
        self.refresh_timer.timeout.connect(self._refresh_loop)
        self.refresh_timer.start()

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(1000)
        self.ui_timer.timeout.connect(self._flush_ui_fps)
        self.ui_timer.start()

        self.camera_controls_timer = QTimer(self)
        self.camera_controls_timer.setInterval(500)
        self.camera_controls_timer.timeout.connect(self._poll_camera_control_values)
        self.camera_controls_timer.start()
        if self.external_engine_mode:
            self.camera_controls_timer.stop()

        self.system_resources_timer = QTimer(self)
        self.system_resources_timer.setInterval(2000)
        self.system_resources_timer.timeout.connect(self._refresh_system_resources)
        self.system_resources_timer.start()

        self.preview_timer = QTimer(self)
        self.preview_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self._tick_camera_preview)

        self.stage_timer = QTimer(self)
        self.stage_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.stage_timer.setInterval(16)
        self.stage_timer.timeout.connect(self._tick_live_stage)
        self.stage_timer.start()

        self._refresh_presets()
        self._refresh_runtime_state()
        self._refresh_benchmarks()
        self._last_benchmark_refresh = time.monotonic()
        self._sync_camera_ui_state()
        if self.terminal_mode:
            QTimer.singleShot(0, self._start_terminal_mode)
        if self.external_engine_mode:
            self.run_toggle_button.setText("RESTART ENGINE")
            self.run_toggle_button.setEnabled(True)
            self.run_toggle_button.setToolTip("Click to restart or stop the background 24/7 AI engine service")
            if self.external_engine_status is None:
                self.status_chip.setText("CONNECTING")

    def _start_terminal_mode(self) -> None:
        """Start the selected physical cameras and enter the touch display view."""
        if not self.current_camera_devices:
            self.status_message.setText("Terminal mode is waiting for camera devices")
            QTimer.singleShot(5000, self._retry_terminal_mode)
            return
        if not self.active_camera_job_ids and self.current_job_id is None:
            self._start_run()
        if self.active_camera_job_ids:
            self._show_visible_feeds_fullscreen()

    def _retry_terminal_mode(self) -> None:
        if not self.terminal_mode or self.active_camera_job_ids or self.current_job_id is not None:
            return
        self._refresh_cameras()
        self._start_terminal_mode()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)
        root_layout.addWidget(splitter)

        stage_panel = QWidget()
        stage_layout = QVBoxLayout(stage_panel)
        stage_layout.setContentsMargins(8, 8, 8, 8)
        stage_layout.setSpacing(8)

        stage_head = QHBoxLayout()
        title = QLabel("SMARTCAMPUS")
        title.setObjectName("stageTitle")
        self.status_chip = QLabel("IDLE")
        self.status_chip.setObjectName("statusChip")
        stage_head.addWidget(title)
        stage_head.addStretch(1)
        self.fullscreen_stage_button = QPushButton()
        self.fullscreen_stage_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMaxButton))
        self.fullscreen_stage_button.setToolTip("Fullscreen visible camera feeds")
        self.fullscreen_stage_button.setFixedSize(30, 28)
        self.fullscreen_stage_button.clicked.connect(self._show_visible_feeds_fullscreen)
        self.rotate_stage_button = QPushButton("ROTATE")
        self.rotate_stage_button.setToolTip("Rotate both camera feeds 90 degrees clockwise")
        self.rotate_stage_button.setFixedHeight(28)
        self.rotate_stage_button.clicked.connect(self._rotate_all_feeds_clockwise)
        stage_head.addWidget(self.rotate_stage_button)
        stage_head.addWidget(self.fullscreen_stage_button)
        stage_head.addWidget(self.status_chip)
        stage_layout.addLayout(stage_head)

        stage_stack = QVBoxLayout()
        stage_stack.setContentsMargins(0, 0, 0, 0)
        stage_stack.setSpacing(10)
        for slot_id in self.CAMERA_SLOT_IDS:
            stage_card = QWidget()
            stage_card_layout = QVBoxLayout(stage_card)
            stage_card_layout.setContentsMargins(0, 0, 0, 0)
            stage_card_layout.setSpacing(6)
            slot_title = QLabel("PRIMARY FEED" if slot_id == "A" else "SECOND FEED")
            slot_title.setObjectName("muted")
            stage_card_layout.addWidget(slot_title)
            stage_label = _VideoStageLabel("NO ACTIVE SESSION")
            stage_label.setObjectName("stageLabel")
            stage_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            stage_label.setMinimumSize(320, 220)
            stage_label.setOverlayLines([])
            stage_label.overlay_clicked.connect(self._clear_displayed_doorway_events)
            stage_label.double_clicked.connect(
                lambda checked=False, selected_slot=slot_id: self._show_stage_fullscreen([selected_slot])
            )
            stage_card_layout.addWidget(stage_label, 1)
            slot_meta = QLabel("No frame selected")
            slot_meta.setObjectName("muted")
            stage_card_layout.addWidget(slot_meta)
            stage_stack.addWidget(stage_card, 1)
            self.stage_cards[slot_id] = stage_card
            self.stage_labels[slot_id] = stage_label
            self.stage_meta_labels[slot_id] = slot_meta
        stage_layout.addLayout(stage_stack, 1)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self._select_frame_index)
        stage_layout.addWidget(self.frame_slider)

        self.frame_summary = QLabel("No frame selected")
        self.frame_summary.setObjectName("muted")
        stage_layout.addWidget(self.frame_summary)

        self.inside_occupancy_summary = QLabel("Confirmed inside: None")
        self.inside_occupancy_summary.setStyleSheet("font-weight: bold; font-size: 13px; color: #38bdf8;")
        stage_layout.addWidget(self.inside_occupancy_summary)

        splitter.addWidget(stage_panel)

        side_panel = QWidget()
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(0)
        side_panel.setMinimumWidth(520)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._wrap_tab_content(self._build_run_tab()), "RUN")
        self.tabs.addTab(self._wrap_tab_content(self._build_enrollment_tab()), "ENROLL")
        self.tabs.addTab(self._wrap_tab_content(self._build_benchmark_tab()), "BENCH")
        self.tabs.addTab(self._wrap_tab_content(self._build_camera_controls_tab()), "CAMERA")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        side_layout.addWidget(self.tabs)
        splitter.addWidget(side_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([860, 720])

        self.setCentralWidget(root)
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.status_message = QLabel("READY")
        status_bar.addPermanentWidget(self.status_message, 1)

    def _wrap_tab_content(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _build_collapsible_group(self, title: str, *, expanded: bool = False) -> tuple[QWidget, QVBoxLayout]:
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 4, 0, 0)
        container_layout.setSpacing(0)

        toggle = QPushButton(("▼  " if expanded else "▶  ") + title)
        toggle.setObjectName("accordionBtn")
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setMinimumHeight(32)
        container_layout.addWidget(toggle)

        body = QWidget()
        body.setObjectName("accordionBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 8, 0, 4)
        body_layout.setSpacing(8)
        body.setVisible(expanded)
        container_layout.addWidget(body)

        def _sync(visible: bool) -> None:
            # Save scroll position before resize, restore after layout settles
            scroll_area: QScrollArea | None = None
            p = container.parentWidget()
            while p is not None:
                if isinstance(p, QScrollArea):
                    scroll_area = p
                    break
                p = p.parentWidget()
            saved = scroll_area.verticalScrollBar().value() if scroll_area else 0

            body.setVisible(visible)
            toggle.setText(("▼  " if visible else "▶  ") + title)

            if scroll_area is not None:
                QTimer.singleShot(0, lambda: scroll_area.verticalScrollBar().setValue(saved))

        toggle.toggled.connect(_sync)
        return container, body_layout

    def _build_run_tab(self) -> QWidget:
        tab = QWidget()
        tab.setMinimumWidth(0)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # ── Source ──────────────────────────────────────────
        source_group = QGroupBox("SOURCE")
        sg = QVBoxLayout(source_group)
        sg.setSpacing(6)

        self.source_mode = QComboBox()
        self.source_mode.addItems(["Camera", "Video"])
        self.source_mode.currentTextChanged.connect(self._sync_source_mode)
        _lbl = QLabel("MODE")
        _lbl.setObjectName("muted")
        sg.addWidget(_lbl)
        sg.addWidget(self.source_mode)

        cam_a_lbl = QLabel("CAMERA A")
        cam_a_lbl.setObjectName("muted")
        camera_a_row = QHBoxLayout()
        self.camera_slot_combos["A"] = QComboBox()
        self.camera_slot_combos["A"].currentIndexChanged.connect(lambda _index: self._preview_selected_camera("A"))
        self.refresh_cameras_button = QPushButton("↻")
        self.refresh_cameras_button.setFixedWidth(34)
        self.refresh_cameras_button.clicked.connect(self._refresh_cameras)
        camera_a_row.addWidget(self.camera_slot_combos["A"], 1)
        camera_a_row.addWidget(self.refresh_cameras_button)
        sg.addWidget(cam_a_lbl)
        sg.addLayout(camera_a_row)
        self.camera_slot_hints["A"] = QLabel("Select the primary stream.")
        self.camera_slot_hints["A"].setWordWrap(True)
        self.camera_slot_hints["A"].setObjectName("muted")
        sg.addWidget(self.camera_slot_hints["A"])

        cam_b_lbl = QLabel("CAMERA B (OPTIONAL)")
        cam_b_lbl.setObjectName("muted")
        camera_b_row = QHBoxLayout()
        self.camera_slot_combos["B"] = QComboBox()
        self.camera_slot_combos["B"].currentIndexChanged.connect(lambda _index: self._preview_selected_camera("B"))
        camera_b_row.addWidget(self.camera_slot_combos["B"], 1)
        sg.addWidget(cam_b_lbl)
        sg.addLayout(camera_b_row)
        self.camera_slot_hints["B"] = QLabel("Select the secondary stream.")
        self.camera_slot_hints["B"].setWordWrap(True)
        self.camera_slot_hints["B"].setObjectName("muted")
        sg.addWidget(self.camera_slot_hints["B"])

        cap_lbl = QLabel("DISPLAY CAP")
        cap_lbl.setObjectName("muted")
        self.display_fps_cap_combo = QComboBox()
        self.display_fps_cap_combo.addItem("Auto", None)
        for fps_cap in (10, 15, 20, 24, 30, 45, 60):
            self.display_fps_cap_combo.addItem(f"{fps_cap} FPS", fps_cap)
        self.display_fps_cap_combo.currentIndexChanged.connect(self._sync_display_fps_cap)
        sg.addWidget(cap_lbl)
        sg.addWidget(self.display_fps_cap_combo)

        focus_lbl = QLabel("FOCUS STREAM")
        focus_lbl.setObjectName("muted")
        self.focus_stream_label = focus_lbl
        self.stream_focus_combo = QComboBox()
        self.stream_focus_combo.addItem("All streams", self.ALL_STREAMS_FOCUS)
        self.stream_focus_combo.addItem("Camera A", "A")
        self.stream_focus_combo.addItem("Camera B", "B")
        self.stream_focus_combo.currentIndexChanged.connect(self._sync_focused_stream)
        sg.addWidget(focus_lbl)
        sg.addWidget(self.stream_focus_combo)

        self.camera_hint = QLabel("Select up to two cameras above to begin preview.")
        self.camera_hint.setWordWrap(True)
        self.camera_hint.setObjectName("muted")
        sg.addWidget(self.camera_hint)

        clip_lbl = QLabel("CLIP")
        clip_lbl.setObjectName("muted")
        video_row = QHBoxLayout()
        self.video_path_label = QLabel("No clip selected")
        self.video_path_label.setObjectName("muted")
        self.pick_video_button = QPushButton("Browse")
        self.pick_video_button.setFixedWidth(70)
        self.pick_video_button.clicked.connect(self._pick_video_file)
        video_row.addWidget(self.video_path_label, 1)
        video_row.addWidget(self.pick_video_button)
        sg.addWidget(clip_lbl)
        sg.addLayout(video_row)
        layout.addWidget(source_group)

        # ── Run toggle ───────────────────────────────────────
        self.run_toggle_button = QPushButton("▶  INITIATE")
        self.run_toggle_button.setObjectName("primaryBtn")
        self.run_toggle_button.setMinimumHeight(38)
        self.run_toggle_button.clicked.connect(self._toggle_run)
        layout.addWidget(self.run_toggle_button)

        # ── Live Diagnostics ─────────────────────────────────
        metrics_group = QGroupBox("DIAGNOSTICS")
        metrics_group_layout = QVBoxLayout(metrics_group)
        metrics_group_layout.setSpacing(8)
        metrics_group_layout.setContentsMargins(8, 12, 8, 8)

        self.stream_summary_widget = QWidget()
        stream_summary_layout = QGridLayout(self.stream_summary_widget)
        stream_summary_layout.setContentsMargins(0, 0, 0, 0)
        stream_summary_layout.setHorizontalSpacing(8)
        stream_summary_layout.setVerticalSpacing(4)
        self.stream_summary_name_labels: dict[str, QLabel] = {}
        self.stream_summary_value_labels: dict[str, QLabel] = {}
        for row, slot_id in enumerate(self.CAMERA_SLOT_IDS):
            name_label = QLabel(f"CAM {slot_id}")
            name_label.setObjectName("muted")
            value_label = QLabel("--")
            value_label.setObjectName("muted")
            value_label.setWordWrap(True)
            stream_summary_layout.addWidget(name_label, row, 0)
            stream_summary_layout.addWidget(value_label, row, 1)
            self.stream_summary_name_labels[slot_id] = name_label
            self.stream_summary_value_labels[slot_id] = value_label
        stream_summary_layout.setColumnStretch(1, 1)
        metrics_group_layout.addWidget(self.stream_summary_widget)

        self.metrics_focus_hint = QLabel("Detailed metrics follow the focused stream.")
        self.metrics_focus_hint.setObjectName("muted")
        metrics_group_layout.addWidget(self.metrics_focus_hint)

        metrics_grid = QWidget()
        metrics_layout = QGridLayout(metrics_grid)
        metrics_layout.setSpacing(4)
        metrics_layout.setContentsMargins(0, 0, 0, 0)

        self.metric_source_fps_current = QLabel("--")
        self.metric_source_fps_average = QLabel("--")
        self.metric_reported_fps_current = QLabel("--")
        self.metric_reported_fps_average = QLabel("--")
        self.metric_unique_fps_current = QLabel("--")
        self.metric_unique_fps_average = QLabel("--")
        self.metric_processed_fps_current = QLabel("--")
        self.metric_processed_fps_average = QLabel("--")
        self.metric_latency_current = QLabel("--")
        self.metric_latency_average = QLabel("--")
        self.metric_track_count = QLabel("--")
        self.metric_pacing = QLabel("--")
        self.metric_face_gate = QLabel("det 0 | qual 0 | pad 0 | scrfd 0\nemb 0 | match 0 | qskip 0 | skip 0")
        self.metric_trend = QLabel("--")
        self.metric_trend.setWordWrap(True)
        self.metric_trend.setMinimumHeight(54)
        self.metric_trend.setMaximumHeight(86)
        self.metric_trend.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.metric_worksplit_current_labels = {
            "Detect": _make_worksplit_value_label(),
            "Denoise": _make_worksplit_value_label(),
            "Face": _make_worksplit_value_label(),
            "Post": _make_worksplit_value_label(),
            "Other": _make_worksplit_value_label(),
        }
        self.metric_worksplit_average_labels = {
            "Detect": _make_worksplit_value_label(),
            "Denoise": _make_worksplit_value_label(),
            "Face": _make_worksplit_value_label(),
            "Post": _make_worksplit_value_label(),
            "Other": _make_worksplit_value_label(),
        }
        self.metric_resolution = QLabel("--")
        self.metric_memory = QLabel("--")
        self.metric_source_fps_title = QLabel("Delivered FPS")
        self.metric_source_fps_title.setObjectName("muted")
        self.metric_unique_fps_title = QLabel("Fresh FPS")
        self.metric_unique_fps_title.setObjectName("muted")
        self.metric_reported_fps_title = QLabel("Camera FPS")
        self.metric_reported_fps_title.setObjectName("muted")

        # RECENT catches live regressions; AVG filters short scheduler/camera jitter.
        for col, txt in ((1, f"RECENT {CURRENT_METRIC_WINDOW_SECONDS:g}s"), (2, f"AVG {ROLLING_METRIC_WINDOW_SECONDS:g}s")):
            hdr = QLabel(txt)
            hdr.setObjectName("muted")
            hdr.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            metrics_layout.addWidget(hdr, 0, col)

        # rows: label | recent | avg
        rows = [
            (self.metric_source_fps_title,    self.metric_source_fps_current,    self.metric_source_fps_average),
            (self.metric_unique_fps_title,    self.metric_unique_fps_current,    self.metric_unique_fps_average),
            (self.metric_reported_fps_title,  self.metric_reported_fps_current,  self.metric_reported_fps_average),
            (QLabel("Process Cap FPS"),        self.metric_processed_fps_current, self.metric_processed_fps_average),
            (QLabel("Latency"),                self.metric_latency_current,       self.metric_latency_average),
            (QLabel("Tracks"),                 self.metric_track_count,           None),
        ]
        for r, (lbl, now, avg) in enumerate(rows, start=1):
            if not lbl.objectName():
                lbl.setObjectName("muted")
            metrics_layout.addWidget(lbl, r, 0)
            metrics_layout.addWidget(now, r, 1)
            if avg is not None:
                metrics_layout.addWidget(avg, r, 2)
            else:
                metrics_layout.addWidget(QLabel(""), r, 2)

        # pacing row
        pac_lbl = QLabel("Pacing")
        pac_lbl.setObjectName("muted")
        metrics_layout.addWidget(pac_lbl, 7, 0)
        metrics_layout.addWidget(self.metric_pacing, 7, 1, 1, 2)

        gate_lbl = QLabel("Face gate")
        gate_lbl.setObjectName("muted")
        metrics_layout.addWidget(gate_lbl, 8, 0)
        metrics_layout.addWidget(self.metric_face_gate, 8, 1, 1, 2)

        # worksplit row
        ws_lbl = QLabel("Work split")
        ws_lbl.setObjectName("muted")
        worksplit_widget = QWidget()
        worksplit_layout = QGridLayout(worksplit_widget)
        worksplit_layout.setContentsMargins(0, 0, 0, 0)
        worksplit_layout.setHorizontalSpacing(8)
        worksplit_layout.setVerticalSpacing(2)
        worksplit_avg_widget = QWidget()
        worksplit_avg_layout = QGridLayout(worksplit_avg_widget)
        worksplit_avg_layout.setContentsMargins(0, 0, 0, 0)
        worksplit_avg_layout.setHorizontalSpacing(8)
        worksplit_avg_layout.setVerticalSpacing(2)
        for row, (label_text, value_label) in enumerate(self.metric_worksplit_current_labels.items()):
            name_label = QLabel(label_text)
            name_label.setObjectName("muted")
            worksplit_layout.addWidget(name_label, row, 0)
            worksplit_layout.addWidget(value_label, row, 1)
        for row, (label_text, value_label) in enumerate(self.metric_worksplit_average_labels.items()):
            name_label = QLabel(label_text)
            name_label.setObjectName("muted")
            worksplit_avg_layout.addWidget(name_label, row, 0)
            worksplit_avg_layout.addWidget(value_label, row, 1)
        worksplit_layout.setColumnStretch(1, 1)
        worksplit_avg_layout.setColumnStretch(1, 1)
        metrics_layout.addWidget(ws_lbl, 9, 0)
        metrics_layout.addWidget(worksplit_widget, 9, 1)
        metrics_layout.addWidget(worksplit_avg_widget, 9, 2)

        memory_label = QLabel("Memory")
        memory_label.setObjectName("muted")
        metrics_layout.addWidget(memory_label, 10, 0)
        metrics_layout.addWidget(self.metric_memory, 10, 1, 1, 2)

        metrics_layout.setColumnMinimumWidth(0, 120)
        metrics_layout.setColumnMinimumWidth(1, 170)
        metrics_layout.setColumnMinimumWidth(2, 170)
        metrics_layout.setColumnStretch(0, 0)
        metrics_layout.setColumnStretch(1, 1)
        metrics_layout.setColumnStretch(2, 1)

        for metric_label in (
            self.metric_source_fps_current, self.metric_source_fps_average,
            self.metric_reported_fps_current, self.metric_reported_fps_average,
            self.metric_unique_fps_current, self.metric_unique_fps_average,
            self.metric_processed_fps_current, self.metric_processed_fps_average,
            self.metric_latency_current, self.metric_latency_average,
        ):
            metric_label.setObjectName("metricValue")
            metric_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.metric_track_count.setObjectName("metricValue")
        self.metric_pacing.setObjectName("metricValue")
        self.metric_face_gate.setObjectName("metricValue")
        self.metric_trend.setObjectName("muted")
        self.metric_pacing.setWordWrap(True)
        self.metric_pacing.setMinimumHeight(48)
        self.metric_pacing.setMaximumHeight(62)
        self.metric_pacing.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.metric_resolution.setWordWrap(True)
        self.metric_resolution.setMinimumHeight(34)
        self.metric_resolution.setMaximumHeight(52)
        self.metric_resolution.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for diagnostic_label in (self.metric_track_count,):
            diagnostic_label.setMinimumHeight(24)
            diagnostic_label.setMaximumHeight(24)
            diagnostic_label.setWordWrap(False)
            diagnostic_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.metric_face_gate.setWordWrap(True)
        self.metric_face_gate.setMinimumHeight(42)
        self.metric_face_gate.setMaximumHeight(54)
        self.metric_face_gate.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.metric_face_gate.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.metric_pacing.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        trend_lbl = QLabel(f"Trend {DIAGNOSTIC_HISTORY_SECONDS:g}s")
        trend_lbl.setObjectName("muted")
        metrics_layout.addWidget(trend_lbl, 11, 0)
        metrics_layout.addWidget(self.metric_trend, 11, 1, 1, 2)
        metrics_group_layout.addWidget(metrics_grid)
        layout.addWidget(metrics_group)

        # Headless widget initializations to maintain property compatibility
        self.track_table = QTableWidget(0, 6)
        self.track_table.setHorizontalHeaderLabels(["#", "Label", "Decision", "Score", "Face", "Reason"])
        self.track_table.itemSelectionChanged.connect(self._sync_selected_track)
        self.enrollment_track = QComboBox()
        self.enrollment_track.currentIndexChanged.connect(self._sync_selected_enrollment_track)
        self.enrollment_label = QLineEdit()
        self.enrollment_start = QPushButton("Start")
        self.enrollment_start.clicked.connect(self._start_guided_enrollment)
        self.enrollment_cancel = QPushButton("Cancel")
        self.enrollment_cancel.clicked.connect(self._cancel_guided_enrollment)
        self.enrollment_commit = QPushButton("Commit")
        self.enrollment_commit.clicked.connect(self._commit_guided_enrollment)
        self.session_summary = QLabel("No active enrollment session")
        self.event_list = QListWidget()
        self.preset_list = QListWidget()
        self.preset_list.currentRowChanged.connect(self._on_preset_selected)
        self.preset_description = QLabel("")
        defaults = default_app_config()
        self.person_confidence = _FloatSlider("Person confidence", minimum=0.1, maximum=0.9, step=0.01, initial=defaults.model.person_confidence)
        self.hold_threshold = _FloatSlider("Face hold threshold", minimum=0.2, maximum=0.8, step=0.01, initial=defaults.face.hold_threshold)
        self.match_threshold = _FloatSlider("Face match threshold", minimum=0.2, maximum=0.9, step=0.01, initial=defaults.face.match_threshold)
        self.match_margin = _FloatSlider("Face match margin", minimum=0.0, maximum=0.2, step=0.01, initial=defaults.face.match_margin if hasattr(defaults.face, 'match_margin') else 0.08)
        self.min_face_size = _IntSlider("Min face size", minimum=32, maximum=160, step=2, initial=defaults.face.min_face_size)
        self.face_check_interval = _IntSlider("Face check interval", minimum=1, maximum=6, step=1, initial=defaults.face.face_check_interval)
        self.use_enrollment_memory = QCheckBox("Use enrolled identities")
        self.use_enrollment_memory.setChecked(defaults.face.use_enrollment_memory)
        layout.addStretch(1)
        return tab

    def _build_enrollment_tab(self) -> QWidget:
        tab = QWidget()
        tab.setMinimumWidth(0)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        backend_group = QGroupBox("Backend Enrollment Memory")
        backend_layout = QVBoxLayout(backend_group)
        self.enrollment_backend_label = QLabel("No preset selected")
        self.enrollment_backend_label.setObjectName("muted")
        backend_actions = QHBoxLayout()
        self.import_enrollment_button = QPushButton("Import JSON")
        self.import_enrollment_button.clicked.connect(self._import_enrollment_json)
        self.export_enrollment_button = QPushButton("Export JSON")
        self.export_enrollment_button.clicked.connect(self._export_enrollment_json)
        self.clear_enrollment_button = QPushButton("Clear")
        self.clear_enrollment_button.clicked.connect(self._clear_enrollment_store)
        backend_actions.addWidget(self.import_enrollment_button)
        backend_actions.addWidget(self.export_enrollment_button)
        backend_actions.addWidget(self.clear_enrollment_button)
        backend_layout.addWidget(self.enrollment_backend_label)
        backend_layout.addLayout(backend_actions)
        layout.addWidget(backend_group)

        identities_group = QGroupBox("Identity Profiles")
        identities_layout = QVBoxLayout(identities_group)
        self.identity_profiles: list[dict] = []
        self.identity_table = QTableWidget(0, 6)
        self.identity_table.setHorizontalHeaderLabels(["Type", "Label", "Embeddings", "Rating", "Status", "Needs"])
        self.identity_table.verticalHeader().setVisible(False)
        self.identity_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.identity_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.identity_table.setMinimumHeight(320)
        self.identity_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.identity_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.identity_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.identity_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.identity_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.identity_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.identity_table.itemSelectionChanged.connect(self._sync_identity_selection)
        identities_layout.addWidget(self.identity_table)
        self.identity_rating_details = QTextEdit()
        self.identity_rating_details.setReadOnly(True)
        self.identity_rating_details.setMinimumHeight(120)
        identities_layout.addWidget(self.identity_rating_details)
        rename_row = QHBoxLayout()
        self.identity_name = QLineEdit()
        self.rename_identity_button = QPushButton("Rename")
        self.rename_identity_button.clicked.connect(self._rename_identity)
        self.delete_identity_button = QPushButton("Delete")
        self.delete_identity_button.clicked.connect(self._delete_identity)
        rename_row.addWidget(self.identity_name, 1)
        rename_row.addWidget(self.rename_identity_button)
        rename_row.addWidget(self.delete_identity_button)
        identities_layout.addLayout(rename_row)
        layout.addWidget(identities_group)
        layout.addStretch(1)
        return tab

    def _build_camera_controls_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        device_group = QGroupBox("CAMERA")
        device_layout = QHBoxLayout(device_group)
        self.camera_control_combo = QComboBox()
        self.camera_control_combo.currentIndexChanged.connect(lambda _index: self._refresh_camera_controls())
        refresh_button = QPushButton()
        refresh_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        refresh_button.setToolTip("Refresh available controls")
        refresh_button.setFixedWidth(34)
        refresh_button.clicked.connect(self._refresh_camera_controls)
        device_layout.addWidget(self.camera_control_combo, 1)
        device_layout.addWidget(refresh_button)
        layout.addWidget(device_group)

        self.camera_controls_status = QLabel("Select a camera")
        self.camera_controls_status.setObjectName("muted")
        self.camera_controls_status.setWordWrap(True)
        layout.addWidget(self.camera_controls_status)

        controls_group = QGroupBox("AVAILABLE CONTROLS")
        self.camera_controls_layout = QVBoxLayout(controls_group)
        self.camera_controls_layout.setSpacing(6)
        layout.addWidget(controls_group)
        layout.addStretch(1)
        return tab

    def _populate_camera_control_devices(self, cameras: list[dict]) -> None:
        if self.camera_control_combo is None:
            return
        previous = self.camera_control_combo.currentData()
        self.camera_control_combo.blockSignals(True)
        self.camera_control_combo.clear()
        self.camera_control_combo.addItem("Choose a camera", None)
        for camera in cameras:
            self.camera_control_combo.addItem(str(camera["name"]), int(camera["index"]))
        selected = self.camera_control_combo.findData(previous)
        if len(cameras) == 1:
            selected = 1
        elif selected < 0:
            selected = 0
        self.camera_control_combo.setCurrentIndex(max(0, selected))
        self.camera_control_combo.blockSignals(False)
        if len(cameras) == 1:
            self._refresh_camera_controls()

    def _clear_camera_control_rows(self) -> None:
        self.camera_control_editors.clear()
        if self.camera_controls_layout is None:
            return
        while self.camera_controls_layout.count():
            item = self.camera_controls_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _refresh_camera_controls(self) -> None:
        if self.camera_control_combo is None or self.camera_controls_layout is None:
            return
        camera_index = self.camera_control_combo.currentData()
        self._clear_camera_control_rows()
        if camera_index is None:
            if self.camera_controls_status is not None:
                self.camera_controls_status.setText("Select a camera")
            return
        try:
            payload = self.runtime.camera_controls(int(camera_index))
        except Exception as exc:
            if self.camera_controls_status is not None:
                self.camera_controls_status.setText(str(exc))
            return
        if self.camera_controls_status is not None:
            self.camera_controls_status.setText(
                self._build_camera_status_text(payload, camera_index)
            )
        self._loading_camera_controls = True
        try:
            for control in payload.get("controls") or []:
                self._add_camera_control_row(int(camera_index), control)
        finally:
            self._loading_camera_controls = False

    @staticmethod
    def _sync_checkbox_label_and_style(editor: QCheckBox, is_checked: bool) -> None:
        if is_checked:
            editor.setText("Enabled")
            editor.setStyleSheet(
                "QCheckBox { color: #50e098; font-weight: bold; font-family: 'Consolas', monospace; font-size: 13px; spacing: 8px; } "
                "QCheckBox::indicator { width: 16px; height: 16px; border: 1.5px solid #38d888; background: #0d3824; border-radius: 3px; } "
                "QCheckBox::indicator:checked { image: url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16'><path fill='none' stroke='%2348f0a0' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round' d='M3.5 8.5L6.5 11.5L12.5 4.5'/></svg>\"); }"
            )
        else:
            editor.setText("Disabled")
            editor.setStyleSheet(
                "QCheckBox { color: #6a8090; font-weight: normal; font-family: 'Consolas', monospace; font-size: 13px; spacing: 8px; } "
                "QCheckBox::indicator { width: 16px; height: 16px; border: 1.5px solid #2a3848; background: #10141a; border-radius: 3px; } "
                "QCheckBox::indicator:unchecked { image: none; }"
            )

    def _add_camera_control_row(self, camera_index: int, control: dict) -> None:
        if self.camera_controls_layout is None:
            return
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(str(control.get("label") or control.get("name")))
        label.setMinimumWidth(185)
        row_layout.addWidget(label)
        control_name = str(control["name"])
        current_value = control.get("value")
        disabled = bool(control.get("inactive") or control.get("read_only"))

        if control.get("type") in {"menu", "integer_menu"} and control.get("options"):
            editor = QComboBox()
            for option in control["options"]:
                editor.addItem(str(option["label"]), int(option["value"]))
            selected = editor.findData(int(current_value or 0))
            editor.setCurrentIndex(max(0, selected))
            editor.currentIndexChanged.connect(
                lambda _index, widget=editor, name=control_name: self._apply_camera_control(
                    camera_index, name, widget.currentData(), refresh_ui=(name == "auto_exposure")
                )
            )
        elif control.get("type") == "bool":
            is_checked = bool(current_value)
            editor = QCheckBox()
            self._sync_checkbox_label_and_style(editor, is_checked)
            editor.setAccessibleName(str(control.get("label") or control_name))
            editor.setChecked(is_checked)
            editor.stateChanged.connect(
                lambda state, widget=editor, name=control_name: (
                    self._sync_checkbox_label_and_style(widget, bool(state)),
                    self._apply_camera_control(
                        camera_index, name, widget.isChecked(), refresh_ui=(name == "adaptive_exposure_enabled")
                    )
                )
            )
        else:
            editor = QSpinBox()
            minimum = control.get("minimum")
            maximum = control.get("maximum")
            editor.setRange(
                -2_147_483_647 if minimum is None else int(minimum),
                2_147_483_647 if maximum is None else int(maximum),
            )
            editor.setSingleStep(max(1, int(control.get("step") or 1)))
            editor.setValue(int(current_value or 0))
            editor.valueChanged.connect(
                lambda val, name=control_name: self._apply_camera_control(
                    camera_index, name, val, refresh_ui=False
                )
            )
        editor.setEnabled(not disabled)
        row_layout.addWidget(editor, 1)
        self.camera_control_editors[control_name] = editor

        reset_button = QPushButton()
        reset_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        reset_button.setToolTip("Reset to camera default")
        reset_button.setFixedWidth(34)
        reset_button.setEnabled(not disabled and control.get("default") is not None)
        reset_button.clicked.connect(
            lambda _checked=False, name=control_name, value=control.get("default"): self._apply_camera_control(
                camera_index, name, value
            )
        )
        row_layout.addWidget(reset_button)
        self.camera_controls_layout.addWidget(row)

    def _apply_camera_control(
        self, camera_index: int, name: str, value: Any, *, refresh_ui: bool = True
    ) -> None:
        if self._loading_camera_controls or value is None:
            return
        try:
            self.runtime.set_camera_control(camera_index, name, value)
        except Exception as exc:
            self._show_error(str(exc))
            self._refresh_camera_controls()
            return
        self._show_info(f"Camera {camera_index}: {name} = {value}")
        if refresh_ui:
            self._refresh_camera_controls()

    def _camera_controls_tab_is_active(self) -> bool:
        return self.tabs.tabText(self.tabs.currentIndex()) == "CAMERA"

    def _poll_camera_control_values(self) -> None:
        if (
            not self._camera_controls_tab_is_active()
            or self._camera_controls_poll_active
            or self.camera_control_combo is None
            or not self.camera_control_editors
        ):
            return
        camera_index = self.camera_control_combo.currentData()
        if camera_index is None:
            return
        self._camera_controls_poll_active = True

        def poll() -> None:
            try:
                payload = self.runtime.camera_controls(int(camera_index))
            except Exception as exc:  # pragma: no cover - hardware/runtime surface
                payload = {"camera_index": int(camera_index), "error": str(exc)}
            try:
                self.camera_controls_notifier.values_ready.emit(payload)
            except RuntimeError:
                pass

        threading.Thread(target=poll, daemon=True).start()

    def _build_camera_status_text(self, payload: dict, camera_index: int) -> str:
        text = f"{payload['camera_name']} | profile {payload['profile_id']} | live + saved"
        slot_id = None
        for s_id, cam_idx in self.preview_camera_index_by_slot.items():
            if cam_idx is not None and int(cam_idx) == int(camera_index):
                slot_id = s_id
                break
        if slot_id:
            metrics = self.preview_metrics_by_slot.get(slot_id) or {}
            display_fps = metrics.get("source_fps")
            delivered_fps = metrics.get("current_unique_fps") or metrics.get("unique_fps")
            driver_fps = metrics.get("reported_source_fps")
            if delivered_fps is not None:
                display_str = "?" if display_fps is None else f"{display_fps:.1f}"
                delivered_str = f"{delivered_fps:.1f}"
                driver_str = "?" if driver_fps is None else f"{driver_fps:.1f}"
                text += f" | display {display_str} FPS | fresh {delivered_str} | driver {driver_str} FPS"
        return text

    def _apply_polled_camera_control_values(self, payload: dict) -> None:
        self._camera_controls_poll_active = False
        if self.camera_control_combo is None:
            return
        selected_camera_index = self.camera_control_combo.currentData()
        if selected_camera_index is None or int(payload.get("camera_index", -1)) != int(selected_camera_index):
            return
        error = payload.get("error")
        if error:
            if self.camera_controls_status is not None:
                self.camera_controls_status.setText(str(error))
            return
        if self.camera_controls_status is not None:
            self.camera_controls_status.setText(
                self._build_camera_status_text(payload, selected_camera_index)
            )

        for control in payload.get("controls") or []:
            editor = self.camera_control_editors.get(str(control.get("name")))
            value = control.get("value")
            if editor is None or value is None:
                continue
            if isinstance(editor, QSpinBox):
                line_edit = editor.lineEdit()
                if editor.hasFocus() and line_edit is not None and line_edit.isModified():
                    continue
                editor.blockSignals(True)
                editor.setValue(int(value))
                editor.blockSignals(False)
            elif isinstance(editor, QComboBox):
                if editor.view().isVisible():
                    continue
                selected = editor.findData(int(value))
                if selected >= 0:
                    editor.blockSignals(True)
                    editor.setCurrentIndex(selected)
                    editor.blockSignals(False)
            elif isinstance(editor, QCheckBox):
                is_checked = bool(value)
                editor.blockSignals(True)
                editor.setChecked(is_checked)
                self._sync_checkbox_label_and_style(editor, is_checked)
                editor.blockSignals(False)

    def _build_benchmark_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(12)

        event_group = QGroupBox("Benchmark Events")
        event_layout = QVBoxLayout(event_group)
        self.event_title = QLineEdit()
        self.event_title.setPlaceholderText("Event title")
        self.event_notes = QTextEdit()
        self.event_notes.setPlaceholderText("Notes")
        self.create_event_button = QPushButton("Create Event")
        self.create_event_button.clicked.connect(self._create_benchmark_event)
        self.benchmark_event_list = QListWidget()
        self.benchmark_event_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.benchmark_event_list.setMinimumHeight(180)
        event_layout.addWidget(self.event_title)
        event_layout.addWidget(self.event_notes)
        event_layout.addWidget(self.create_event_button)
        event_layout.addWidget(self.benchmark_event_list)
        layout.addWidget(event_group)

        view_group = QGroupBox("Views And Suites")
        view_layout = QVBoxLayout(view_group)
        view_form = QFormLayout()
        self.view_label = QLineEdit()
        self.view_camera_role = QComboBox()
        self.view_camera_role.addItems(["standalone", "inside_cam", "outside_cam"])
        self.view_direction = QComboBox()
        self.view_direction.addItems(["entry", "exit"])
        self.add_view_button = QPushButton("Add View From Clip")
        self.add_view_button.clicked.connect(self._add_benchmark_view)
        view_form.addRow("View label", self.view_label)
        view_form.addRow("Camera role", self.view_camera_role)
        view_form.addRow("Direction", self.view_direction)
        view_layout.addLayout(view_form)
        view_layout.addWidget(self.add_view_button)

        self.suite_name = QLineEdit()
        self.suite_name.setPlaceholderText("Suite name")
        self.suite_preset_list = QListWidget()
        self.suite_preset_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.suite_preset_list.setMinimumHeight(140)
        self.stress_preset_list = QListWidget()
        self.stress_preset_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.stress_preset_list.setMinimumHeight(120)
        self.create_suite_button = QPushButton("Create Suite")
        self.create_suite_button.clicked.connect(self._create_benchmark_suite)
        view_layout.addWidget(QLabel("Suite presets"))
        view_layout.addWidget(self.suite_preset_list)
        view_layout.addWidget(QLabel("Stress presets"))
        view_layout.addWidget(self.stress_preset_list)
        view_layout.addWidget(self.suite_name)
        view_layout.addWidget(self.create_suite_button)
        layout.addWidget(view_group)

        suite_group = QGroupBox("Suites And Review")
        suite_layout = QVBoxLayout(suite_group)
        self.suite_list = QListWidget()
        self.suite_list.setMinimumHeight(140)
        self.suite_list.currentRowChanged.connect(self._on_suite_selected)
        self.case_table = QTableWidget(0, 6)
        self.case_table.setHorizontalHeaderLabels(["Case", "Preset", "View", "Status", "Events", "Known"])
        self.case_table.verticalHeader().setVisible(False)
        self.case_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.case_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.case_table.setMinimumHeight(220)
        self.case_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.case_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.case_table.itemSelectionChanged.connect(self._on_case_selected)
        review_form = QFormLayout()
        self.review_identity = QComboBox()
        self.review_direction = QComboBox()
        self.review_usable = QComboBox()
        for combo in (self.review_identity, self.review_direction, self.review_usable):
            combo.addItems(["Unset", "Yes", "No"])
        self.review_notes = QTextEdit()
        self.review_notes.setPlaceholderText("Review notes")
        self.save_review_button = QPushButton("Save Review")
        self.save_review_button.clicked.connect(self._save_case_review)
        review_form.addRow("Identity correct", self.review_identity)
        review_form.addRow("Direction correct", self.review_direction)
        review_form.addRow("Usable for prod", self.review_usable)
        review_form.addRow("Notes", self.review_notes)
        suite_layout.addWidget(self.suite_list)
        suite_layout.addWidget(self.case_table)
        suite_layout.addLayout(review_form)
        suite_layout.addWidget(self.save_review_button)
        layout.addWidget(suite_group)
        layout.addStretch(1)
        return tab

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
              background: #06080c;
              color: #dce8f0;
              font-family: 'Consolas', 'Cascadia Code', 'Courier New', monospace;
              font-size: 14px;
            }
            QMainWindow::separator { background: #1a2028; width: 1px; height: 1px; }

            QGroupBox {
              border: 1px solid #263848;
              border-radius: 0px;
              margin-top: 14px;
              padding: 14px 12px 10px 12px;
              font-size: 10px;
              font-weight: 700;
              letter-spacing: 0.12em;
              color: #4a7080;
              background: #080b10;
            }
            QGroupBox::title {
              subcontrol-origin: margin;
              left: 10px;
              padding: 0 6px;
              background: #080b10;
            }

            QPushButton {
              background: #0e1620;
              border: 1px solid #2e4050;
              border-radius: 0px;
              padding: 9px 16px;
              color: #9abccc;
              font-family: 'Consolas', monospace;
              font-size: 11px;
              font-weight: 700;
              letter-spacing: 0.08em;
            }
            QPushButton:hover {
              background: #12202c;
              border-color: #5a8898;
              color: #dce8f0;
            }
            QPushButton:pressed { background: #080e14; }

            QPushButton#primaryBtn {
              background: #071810;
              border: 1px solid #1a6040;
              color: #48c890;
              letter-spacing: 0.1em;
            }
            QPushButton#primaryBtn:hover {
              background: #0a2018;
              border-color: #48c890;
              color: #78e8b0;
            }

            QPushButton#dangerBtn {
              background: #180808;
              border: 1px solid #602020;
              color: #c86868;
              letter-spacing: 0.1em;
            }
            QPushButton#dangerBtn:hover {
              background: #200c0c;
              border-color: #c86868;
              color: #e88888;
            }


            QPushButton#accordionBtn {
              background: #0a0e14;
              border: none;
              border-top: 1px solid #263848;
              border-bottom: 1px solid #1a2430;
              border-radius: 0px;
              padding: 8px 12px;
              color: #5a8898;
              font-size: 11px;
              font-weight: 700;
              letter-spacing: 0.1em;
              text-align: left;
            }
            QPushButton#accordionBtn:hover { background: #0e1620; color: #8aaabb; border-top-color: #3a5868; }
            QPushButton#accordionBtn:checked { color: #58d898; border-top-color: #2a6848; }

            QWidget#accordionBody {
              border-left: 2px solid #1a2830;
              padding-left: 8px;
            }


            QLineEdit, QTextEdit, QComboBox {
              background: #060a10;
              border: 1px solid #243040;
              border-radius: 0px;
              padding: 6px 8px;
              color: #b8d0dc;
              font-family: 'Consolas', monospace;
              selection-background-color: #0a3040;
            }
            QLineEdit:focus, QTextEdit:focus, QComboBox:focus { border-color: #3a6878; }

            QListWidget, QTableWidget {
              background: #060a10;
              border: 1px solid #1e2e3a;
              border-radius: 0px;
              gridline-color: #10181e;
              color: #b8d0dc;
            }
            QListWidget::item:hover, QTableWidget::item:hover { background: #0c1620; }
            QListWidget::item:selected, QTableWidget::item:selected {
              background: #0a2838;
              color: #88c8e0;
            }
            QComboBox::drop-down { border: none; padding-right: 6px; }
            QComboBox QAbstractItemView {
              background: #060a10;
              border: 1px solid #1a2430;
              selection-background-color: #082030;
            }

            QScrollArea { border: none; background: transparent; }
            QScrollBar:vertical {
              background: #040608; width: 6px; margin: 0; border-radius: 0px;
            }
            QScrollBar::handle:vertical { background: #1a2830; min-height: 20px; }
            QScrollBar::handle:vertical:hover { background: #2a4858; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
            QScrollBar:horizontal {
              background: #040608; height: 6px; margin: 0; border-radius: 0px;
            }
            QScrollBar::handle:horizontal { background: #1a2830; min-width: 20px; }
            QScrollBar::handle:horizontal:hover { background: #2a4858; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

            QHeaderView::section {
              background: #080c12;
              border: none;
              border-bottom: 1px solid #243040;
              border-right: 1px solid #141e28;
              padding: 7px 8px;
              color: #3a6070;
              font-size: 10px;
              font-weight: 700;
              letter-spacing: 0.1em;
            }

            QTabWidget::pane { border: none; border-left: 1px solid #1a2430; }
            QTabWidget::tab-bar { alignment: right; }
            QTabBar::tab {
              background: #060a10;
              border: 1px solid #1e2e3a;
              border-bottom: none;
              border-radius: 0px;
              padding: 9px 22px;
              margin-right: 2px;
              color: #3a6070;
              font-size: 10px;
              font-weight: 700;
              letter-spacing: 0.14em;
            }
            QTabBar::tab:hover { color: #78a8b8; background: #080e16; }
            QTabBar::tab:selected {
              background: #080b10;
              color: #dce8f0;
              border-top: 1px solid #48c890;
            }

            QSlider::groove:horizontal {
              background: #0e1820; height: 2px; border-radius: 0px;
            }
            QSlider::handle:horizontal {
              background: #48c890; width: 12px; height: 12px; margin: -5px 0; border-radius: 0px;
            }
            QSlider::handle:horizontal:hover { background: #78e8b0; }
            QSlider::sub-page:horizontal { background: #1a5840; }

            QStatusBar {
              background: #030507;
              border-top: 1px solid #101820;
              color: #2a4858;
              font-size: 10px;
              letter-spacing: 0.06em;
            }
            QMenuBar {
              background: #030507;
              border-bottom: 1px solid #101820;
              color: #3a5868;
              font-size: 10px;
              letter-spacing: 0.08em;
            }
            QMenuBar::item:selected { background: #0a1218; color: #c8d8e0; }
            QMenu { background: #060a10; border: 1px solid #1a2430; }
            QMenu::item:selected { background: #082030; }

            QLabel#stageTitle {
              font-size: 16px;
              font-weight: 700;
              letter-spacing: 0.2em;
              color: #e0eaf0;
              font-family: 'Consolas', monospace;
            }
            QLabel#statusChip {
              background: #060e08;
              border: 1px solid #1a5030;
              border-radius: 0px;
              padding: 3px 14px;
              color: #48c890;
              font-size: 10px;
              font-weight: 700;
              letter-spacing: 0.16em;
            }
            QLabel#stageLabel {
              border: 1px solid #141e28;
              border-radius: 0px;
              background: #030507;
              color: #1a3040;
              letter-spacing: 0.12em;
            }
            QLabel#muted {
              color: #4a6878;
              font-size: 11px;
              letter-spacing: 0.04em;
            }
            QLabel#metricValue {
              font-family: 'Consolas', 'Cascadia Code', monospace;
              color: #58d898;
              font-weight: 700;
              font-size: 18px;
              letter-spacing: 0.02em;
            }
            """
        )

    def _create_menu(self) -> None:
        open_action = QAction("Open Clip", self)
        open_action.triggered.connect(self._pick_video_file)
        export_action = QAction("Export Enrollment", self)
        export_action.triggered.connect(self._export_enrollment_json)
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")
        file_menu.addAction(open_action)
        file_menu.addAction(export_action)

    def _show_error(self, message: str) -> None:
        self.status_message.setText(message)
        if self.terminal_mode:
            logger.error("%s", message)
            return
        QMessageBox.critical(self, "SmartCampus", message)

    def _show_info(self, message: str) -> None:
        self.status_message.setText(message)

    def _refresh_presets(self) -> None:
        payload = self.runtime.get_model_presets()
        self.presets = payload["presets"]
        self.preset_list.clear()
        self.suite_preset_list.clear()
        for preset in self.presets:
            item = QListWidgetItem(f"{preset['label']}\n{preset['description']}")
            item.setData(Qt.ItemDataRole.UserRole, preset)
            if not preset["available"]:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setText(f"{item.text()}\nUnavailable: {preset['reason']}")
            self.preset_list.addItem(item)
            suite_item = QListWidgetItem(preset["label"])
            suite_item.setData(Qt.ItemDataRole.UserRole, preset["id"])
            self.suite_preset_list.addItem(suite_item)

        if self.presets:
            default_index = next((index for index, preset in enumerate(self.presets) if preset["id"] == "yolo26s-bytetrack-adaface-efficient"), 0)
            self.preset_list.setCurrentRow(default_index)

        self.stress_preset_list.clear()
        for preset in self.runtime.list_stress_presets()["stress_presets"]:
            item = QListWidgetItem(f"{preset['label']} - {preset['description']}")
            item.setData(Qt.ItemDataRole.UserRole, preset["id"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.stress_preset_list.addItem(item)

    def _refresh_runtime_state(self) -> None:
        self._stop_camera_preview()
        if self.external_engine_mode:
            self._tick_external_engine()
            self._refresh_active_enrollment()
            return
        self._refresh_cameras()
        if not self.current_camera_devices:
            self.status_message.setText("Ready. No native camera inputs found.")
        self._refresh_active_enrollment()

    def _populate_camera_list(self, cameras: list[dict]) -> None:
        self.current_camera_devices = cameras
        self._populate_camera_control_devices(cameras)
        previous_selection = {
            slot_id: None if self._selected_camera(slot_id) is None else int(self._selected_camera(slot_id)["index"])
            for slot_id in self.CAMERA_SLOT_IDS
        }
        default_by_slot = _default_camera_indices(cameras)
        # Reassert the named Arducam as Camera B after device re-enumeration
        # instead of allowing a stale combo
        # selection from the previous index order to silently swap the feeds.
        preferred_secondary = default_by_slot.get("B")
        if preferred_secondary is not None:
            preferred_camera = next(
                (camera for camera in cameras if int(camera["index"]) == preferred_secondary),
                None,
            )
            if _is_arducam_camera(preferred_camera or {}):
                previous_selection["B"] = preferred_secondary
                if previous_selection.get("A") == preferred_secondary:
                    previous_selection["A"] = default_by_slot.get("A")
        for slot_id, combo in self.camera_slot_combos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("Choose a camera" if slot_id == "A" else "Off (single camera)", None)
            for camera in cameras:
                combo.addItem(camera["name"], int(camera["index"]))
            desired_index = previous_selection.get(slot_id)
            if desired_index is None and slot_id in default_by_slot:
                desired_index = default_by_slot[slot_id]
            match_index = combo.findData(desired_index)
            combo.setCurrentIndex(0 if match_index < 0 else match_index)
            combo.blockSignals(False)
        if not cameras:
            self.camera_hint.setText("Refresh cameras, then select up to two streams to start preview.")
            for slot_id in self.CAMERA_SLOT_IDS:
                self.camera_slot_hints[slot_id].setText("No camera available in this slot.")
            self._sync_camera_ui_state()
            return
        for slot_id in self.CAMERA_SLOT_IDS:
            selected = self._selected_camera(slot_id)
            if selected is None:
                self.camera_slot_hints[slot_id].setText(
                    "Primary stream will appear here." if slot_id == "A" else "Add a second camera only if you need split coverage."
                )
            else:
                self.camera_slot_hints[slot_id].setText(
                    f"Camera {slot_id}: {selected['name']} on index {selected['index']}."
                )
        self.camera_hint.setText("Start with Camera A. Add Camera B only when you need a second live feed.")
        self._sync_camera_ui_state()

    def _refresh_cameras(self) -> None:
        if self.external_engine_mode:
            self._tick_external_engine()
            return
        self._stop_camera_preview()
        if hasattr(self.runtime, "refresh_camera_devices"):
            self.runtime.refresh_camera_devices()
        cameras = self.runtime.runtime_cameras()["cameras"]
        self._populate_camera_list(cameras)
        if cameras:
            self.status_message.setText(f"Found {len(cameras)} native camera input(s).")
            hinted = [camera.get("system_name_hint") for camera in cameras if camera.get("system_name_hint")]
            if hinted:
                self.camera_hint.setText(
                    "Windows device hint(s): " + ", ".join(hinted) + ". "
                    "Select up to two devices to start preview."
                )
        else:
            self.status_message.setText("No native camera inputs found.")
        if cameras and not self.terminal_mode:
            self._preview_selected_camera("A")

    def _refresh_active_enrollment(self) -> None:
        backend_id = self._selected_backend_id()
        if not backend_id:
            self.enrollment_backend_label.setText("No preset selected")
            return
        previous_identity: tuple[str, str] | None = None
        selected_items = self.identity_table.selectedItems()
        if selected_items:
            row = selected_items[0].row()
            if 0 <= row < len(self.identity_profiles):
                identity = self.identity_profiles[row]
                previous_identity = (str(identity.get("kind")), str(identity.get("id") or identity.get("label")))
        payload = self.runtime.get_active_enrollment(backend_id)
        profile_payload = (
            self.runtime.get_identity_profiles(backend_id)
            if hasattr(self.runtime, "get_identity_profiles")
            else {
                "profiles": [
                    {
                        "kind": "enrollment",
                        "id": identity["label"],
                        "label": identity["label"],
                        "embedding_count": identity["embedding_count"],
                        "rating": {},
                    }
                    for identity in payload.get("identities", [])
                ]
            }
        )
        self.enrollment_backend_label.setText(f"Active backend: {payload['embedding_backend']}")
        self.identity_profiles = profile_payload["profiles"]
        self.identity_table.blockSignals(True)
        self.identity_table.setRowCount(len(self.identity_profiles))
        selected_row = -1
        for row, identity in enumerate(self.identity_profiles):
            rating = identity.get("rating") or {}
            needs = rating.get("needs") or []
            identity_key = (str(identity.get("kind")), str(identity.get("id") or identity.get("label")))
            if previous_identity is not None and identity_key == previous_identity:
                selected_row = row
            _set_table_item(self.identity_table, row, 0, identity["kind"])
            _set_table_item(self.identity_table, row, 1, identity["label"])
            _set_table_item(self.identity_table, row, 2, identity["embedding_count"])
            _set_table_item(self.identity_table, row, 3, rating.get("score_10"))
            _set_table_item(self.identity_table, row, 4, rating.get("status"))
            _set_table_item(self.identity_table, row, 5, ", ".join(needs[:3]))
        self.identity_table.blockSignals(False)
        if selected_row >= 0:
            self.identity_table.selectRow(selected_row)
            self._show_identity_rating(self.identity_profiles[selected_row])
        else:
            self.identity_table.clearSelection()
            self.identity_rating_details.clear()
        self._last_identity_profile_refresh = time.monotonic()

    def _identity_tab_is_active(self) -> bool:
        return self.tabs.tabText(self.tabs.currentIndex()) == "ENROLL"

    def _refresh_active_enrollment_if_due(self, *, force: bool = False) -> None:
        if not force and not self._identity_tab_is_active():
            return
        now = time.monotonic()
        if not force and now - self._last_identity_profile_refresh < self._identity_profile_refresh_interval:
            return
        self._refresh_active_enrollment()

    def _on_tab_changed(self, _index: int) -> None:
        if self._identity_tab_is_active():
            self._refresh_active_enrollment_if_due(force=True)
        elif self._camera_controls_tab_is_active():
            self._refresh_camera_controls()

    def _refresh_benchmarks(self) -> None:
        selected_event_ids = set(self._selected_event_ids())
        current_suite_item = self.suite_list.currentItem()
        current_suite_id = None if current_suite_item is None else current_suite_item.data(Qt.ItemDataRole.UserRole)["id"]
        self.events = self.runtime.list_benchmark_events()["events"]
        self.benchmark_event_list.clear()
        for event in self.events:
            item = QListWidgetItem(f"{event['title']} ({len(event['views'])} views)")
            item.setData(Qt.ItemDataRole.UserRole, event)
            self.benchmark_event_list.addItem(item)
            if event["id"] in selected_event_ids:
                item.setSelected(True)
        self.suites = self.runtime.list_benchmark_suites()["suites"]
        self.suite_list.clear()
        selected_suite_row = -1
        for row, suite in enumerate(self.suites):
            item = QListWidgetItem(f"{suite['name']} | {suite['status']}")
            item.setData(Qt.ItemDataRole.UserRole, suite)
            self.suite_list.addItem(item)
            if suite["id"] == current_suite_id:
                selected_suite_row = row
        if selected_suite_row >= 0:
            self.suite_list.setCurrentRow(selected_suite_row)
        self._last_benchmark_refresh = time.monotonic()

    def _refresh_benchmarks_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_benchmark_refresh < self._benchmark_refresh_interval:
            return
        self._refresh_benchmarks()

    def _selected_preset(self) -> dict | None:
        current = self.preset_list.currentItem()
        return None if current is None else current.data(Qt.ItemDataRole.UserRole)

    def _selected_backend_id(self) -> str | None:
        preset = self._selected_preset()
        if preset is None:
            return None
        return backend_id_for_name(preset["config"]["model"]["face_backend"])

    def _camera_for_index(self, camera_index: int | None) -> dict | None:
        if camera_index is None:
            return None
        return next((item for item in self.current_camera_devices if int(item["index"]) == int(camera_index)), None)

    def _selected_camera(self, slot_id: str = "A") -> dict | None:
        combo = self.camera_slot_combos.get(slot_id)
        if combo is None:
            return None
        current = combo.currentData()
        return self._camera_for_index(None if current is None else int(current))

    def _selected_cameras_for_run(self) -> dict[str, dict]:
        selected: dict[str, dict] = {}
        for slot_id in self.CAMERA_SLOT_IDS:
            camera = self._selected_camera(slot_id)
            if camera is not None:
                selected[slot_id] = camera
        return selected

    def _set_camera_slot_run_hint(self, slot_id: str, camera: dict | None, payload: dict) -> None:
        metrics = payload.get("metrics") or {}
        ai_input_fps = metrics.get("current_ai_input_unique_fps", metrics.get("ai_input_unique_fps"))
        capture_fps = metrics.get("current_capture_unique_fps", metrics.get("capture_unique_fps"))
        pipeline_fps = metrics.get("current_processed_fps", metrics.get("processed_fps"))
        reported_fps = metrics.get("current_reported_source_fps", metrics.get("reported_source_fps"))
        width = metrics.get("source_width")
        height = metrics.get("source_height")
        backend = metrics.get("source_backend")
        fourcc = metrics.get("source_fourcc")
        tracks = payload.get("tracks") or []
        visible_faces = sum(1 for track in tracks if track.get("face_bbox"))
        track_summary = f"{visible_faces} face / {len(tracks)} track" + ("" if len(tracks) == 1 else "s")
        camera_name = "Unknown camera" if camera is None else str(camera["name"])
        parts = [f"Camera {slot_id}: {camera_name}"]
        if width and height:
            source_text = f"{width}x{height}"
            if backend:
                source_text += f" | {backend}"
            if fourcc:
                source_text += f"/{fourcc}"
            parts.append(source_text)
        if capture_fps is not None:
            parts.append(f"camera fresh {capture_fps:.1f} FPS")
        if ai_input_fps is not None:
            parts.append(f"AI fresh {ai_input_fps:.1f} FPS")
        if pipeline_fps is not None:
            processing_ms = 1000.0 / pipeline_fps if pipeline_fps > 0 else None
            if processing_ms is not None:
                parts.append(f"lat {processing_ms:.1f} ms")
        if reported_fps is not None:
            parts.append(f"camera {reported_fps:.1f} FPS")
        parts.append(track_summary)
        self.camera_slot_hints[slot_id].setText(" | ".join(parts))

    def _on_preset_selected(self) -> None:
        preset = self._selected_preset()
        if preset is None:
            return
        self.preset_description.setText(preset["description"])
        config = preset["config"]
        self.person_confidence.set_value(config["model"]["person_confidence"])
        self.hold_threshold.set_value(config["face"]["hold_threshold"])
        self.match_threshold.set_value(config["face"]["match_threshold"])
        self.match_margin.set_value(config["face"]["match_margin"])
        self.min_face_size.set_value(config["face"]["min_face_size"])
        self.face_check_interval.set_value(config["face"]["face_check_interval"])
        self._refresh_active_enrollment()

    def _sync_source_mode(self) -> None:
        is_video = self.source_mode.currentText() == "Video"
        self.pick_video_button.setEnabled(is_video)
        for combo in self.camera_slot_combos.values():
            combo.setEnabled(not is_video)
        self.refresh_cameras_button.setEnabled(not is_video)
        self.stream_focus_combo.setEnabled(not is_video)
        if is_video:
            self._stop_camera_preview()
        self._sync_camera_ui_state()

    def _apply_display_timer_policy(self) -> None:
        if self.display_fps_cap is None or self.display_fps_cap <= 0:
            interval_ms = 16
        else:
            interval_ms = max(1, int(round(1000.0 / float(self.display_fps_cap))))
        self.preview_timer.setInterval(interval_ms)
        self.stage_timer.setInterval(interval_ms)

    def _sync_display_fps_cap(self) -> None:
        self.display_fps_cap = self.display_fps_cap_combo.currentData()
        self._apply_display_timer_policy()
        for slot_id in self.CAMERA_SLOT_IDS:
            self.preview_frame_times_by_slot[slot_id].clear()
            self.preview_last_render_time_by_slot[slot_id] = None
            self.preview_last_text_update_time_by_slot[slot_id] = None
            self.live_last_render_time_by_slot[slot_id] = None

    def _display_interval_seconds(self, *, stream_count: int) -> float:
        if self.display_fps_cap is not None and self.display_fps_cap > 0:
            return 1.0 / float(self.display_fps_cap)
        per_stream_fps = AUTO_DISPLAY_TOTAL_FPS / max(1, int(stream_count))
        return 1.0 / per_stream_fps

    def _should_render_slot(
        self,
        slot_id: str,
        last_render_times: dict[str, float | None],
        *,
        stream_count: int,
        now: float,
    ) -> bool:
        last_render_time = last_render_times.get(slot_id)
        if last_render_time is None:
            last_render_times[slot_id] = now
            return True
        interval_seconds = self._display_interval_seconds(stream_count=stream_count)
        if interval_seconds <= 0.0 or now - last_render_time >= interval_seconds:
            last_render_times[slot_id] = now
            return True
        return False

    def _sync_camera_ui_state(self) -> None:
        selected_slots = {slot_id for slot_id in self.CAMERA_SLOT_IDS if self._selected_camera(slot_id) is not None}
        visible_slots = set(selected_slots)
        visible_slots.update(self.active_camera_job_ids.keys())
        visible_slots.update(self.stopping_camera_job_ids.keys())
        visible_slots.update(
            slot_id for slot_id in self.CAMERA_SLOT_IDS if bool(self.preview_metrics_by_slot.get(slot_id))
        )
        visible_slots.add("A")
        for slot_id, card in self.stage_cards.items():
            card.setVisible(slot_id in visible_slots)
        focusable_slots = set(selected_slots)
        focusable_slots.update(self.active_camera_job_ids.keys())
        focusable_slots.update(
            slot_id for slot_id in self.CAMERA_SLOT_IDS if bool(self.preview_metrics_by_slot.get(slot_id))
        )
        if len(focusable_slots) > 1:
            valid_focuses = set(focusable_slots)
            valid_focuses.add(self.ALL_STREAMS_FOCUS)
            default_focus = self.ALL_STREAMS_FOCUS
        else:
            valid_focuses = set(focusable_slots)
            default_focus = next(iter(focusable_slots), "A")
        should_promote_to_all = (
            len(focusable_slots) > 1
            and self._last_focusable_stream_count <= 1
            and self.focused_stream_slot in self.CAMERA_SLOT_IDS
        )
        if self.focused_stream_slot not in valid_focuses or should_promote_to_all:
            self.focused_stream_slot = default_focus
            focus_index = self.stream_focus_combo.findData(self.focused_stream_slot)
            if focus_index >= 0:
                self.stream_focus_combo.setCurrentIndex(focus_index)
        show_focus = len(focusable_slots) > 1
        self.focus_stream_label.setVisible(show_focus)
        self.stream_focus_combo.setVisible(show_focus)
        self.stream_focus_combo.setEnabled(show_focus and self.source_mode.currentText() == "Camera")
        self._refresh_stream_summary(visible_slots, focusable_slots)
        self._last_focusable_stream_count = len(focusable_slots)

    def _refresh_stream_summary(self, visible_slots: set[str], focusable_slots: set[str]) -> None:
        dual_view = len(focusable_slots) > 1
        self.stream_summary_widget.setVisible(bool(focusable_slots))
        self.metrics_focus_hint.setVisible(dual_view)
        for slot_id in self.CAMERA_SLOT_IDS:
            name_label = self.stream_summary_name_labels[slot_id]
            value_label = self.stream_summary_value_labels[slot_id]
            row_visible = slot_id in visible_slots and (
                slot_id == "A"
                or slot_id in focusable_slots
                or slot_id in self.active_camera_job_ids
                or slot_id in self.stopping_camera_job_ids
                or bool(self.preview_metrics_by_slot.get(slot_id))
            )
            name_label.setVisible(row_visible)
            value_label.setVisible(row_visible)
            if not row_visible:
                continue
            camera = self._selected_camera(slot_id)
            title = f"CAM {slot_id}"
            if camera is not None:
                title += f"  {camera['name']}"
            if slot_id == self.focused_stream_slot and dual_view:
                title += "  [focus]"
            name_label.setText(title)

            payload = self.camera_job_payloads.get(slot_id)
            metrics = (payload or {}).get("metrics") or self.preview_metrics_by_slot.get(slot_id) or {}
            source_fps = metrics.get("current_source_fps", metrics.get("source_fps"))
            capture_fps = metrics.get("current_capture_unique_fps", metrics.get("capture_unique_fps"))
            ai_input_fps = metrics.get("current_ai_input_unique_fps", metrics.get("ai_input_unique_fps"))
            pipeline_fps = metrics.get("current_processed_fps", metrics.get("processed_fps"))
            width = metrics.get("source_width")
            height = metrics.get("source_height")
            backend = metrics.get("source_backend")
            fourcc = metrics.get("source_fourcc")
            if payload is not None:
                tracks = payload.get("tracks") or []
                visible_faces = sum(1 for track in tracks if track.get("face_bbox"))
                track_summary = f"{visible_faces} face / {len(tracks)} track" + ("" if len(tracks) == 1 else "s")
                parts = [str(payload.get("status") or "run")]
                if capture_fps is not None:
                    parts.append(f"cam fresh {capture_fps:.1f} FPS")
                if ai_input_fps is not None:
                    parts.append(f"AI fresh {ai_input_fps:.1f} FPS")
                if pipeline_fps is not None:
                    processing_ms = 1000.0 / pipeline_fps if pipeline_fps > 0 else None
                    if processing_ms is not None:
                        parts.append(f"lat {processing_ms:.1f} ms")
                parts.append(track_summary)
            elif metrics:
                parts = ["preview"]
                if source_fps is not None:
                    parts.append(f"display {source_fps:.1f} FPS")
                unique_fps = metrics.get("current_unique_fps", metrics.get("unique_fps"))
                if unique_fps is not None:
                    parts.append(f"fresh {unique_fps:.1f} FPS")
            else:
                parts = ["idle"]
            if width and height:
                source_text = f"{width}x{height}"
                if backend:
                    source_text += f" {backend}"
                if fourcc:
                    source_text += f"/{fourcc}"
                parts.append(source_text)
            value_label.setText(" | ".join(parts))

    def _aggregate_camera_payloads(self) -> dict:
        payloads = {
            slot_id: payload
            for slot_id, payload in self.camera_job_payloads.items()
            if (self.external_engine_mode or slot_id in self.active_camera_job_ids) and payload is not None
        }
        if not payloads:
            return {}

        def sum_metric(*names: str) -> float | None:
            total = 0.0
            found = False
            for payload in payloads.values():
                metrics = payload.get("metrics") or {}
                value = None
                for name in names:
                    if metrics.get(name) is not None:
                        value = metrics.get(name)
                        break
                coerced = _coerce_float(value)
                if coerced is None:
                    continue
                total += coerced
                found = True
            return round(total, 2) if found else None

        def max_metric(*names: str) -> float | None:
            values: list[float] = []
            for payload in payloads.values():
                metrics = payload.get("metrics") or {}
                value = None
                for name in names:
                    if metrics.get(name) is not None:
                        value = metrics.get(name)
                        break
                coerced = _coerce_float(value)
                if coerced is not None:
                    values.append(coerced)
            return round(max(values), 2) if values else None

        first_metrics = next(iter(payloads.values())).get("metrics") or {}
        total_faces = 0
        total_tracks = 0
        for payload in payloads.values():
            tracks = payload.get("tracks") or []
            total_tracks += len(tracks)
            total_faces += sum(1 for track in tracks if track.get("face_bbox"))

        aggregate = dict(first_metrics)
        aggregate.update(
            {
                "diagnostic_scope": "all",
                "active_stream_count": len(payloads),
                "dual_batch_size": max_metric("dual_batch_size") or len(payloads),
                "dual_batch_wait_ms": max_metric("dual_batch_wait_ms"),
                "dual_adaptive_batch_wait_ms": max_metric("dual_adaptive_batch_wait_ms"),
                "cross_stream_faceid_batch": any(
                    bool((payload.get("metrics") or {}).get("cross_stream_faceid_batch"))
                    for payload in payloads.values()
                ),
                "current_capture_unique_fps": sum_metric("current_capture_unique_fps", "capture_unique_fps"),
                "capture_unique_fps": sum_metric("capture_unique_fps"),
                "current_ai_input_fps": sum_metric("current_ai_input_fps", "current_source_fps", "source_fps"),
                "ai_input_fps": sum_metric("ai_input_fps", "source_fps"),
                "current_ai_input_unique_fps": sum_metric("current_ai_input_unique_fps", "current_unique_fps", "unique_fps"),
                "ai_input_unique_fps": sum_metric("ai_input_unique_fps", "unique_fps"),
                "current_reported_source_fps": sum_metric("current_reported_source_fps", "reported_source_fps"),
                "reported_source_fps": sum_metric("reported_source_fps"),
                "current_processed_fps": sum_metric("current_processed_fps", "processed_fps"),
                "processed_fps": sum_metric("processed_fps"),
                "current_processing_ms": max_metric("current_processing_ms", "last_processing_ms"),
                "average_processing_ms": max_metric("average_processing_ms"),
                "current_detect_ms": max_metric("current_detect_ms", "detect_ms"),
                "average_detect_ms": max_metric("average_detect_ms"),
                "current_face_ms": max_metric("current_face_ms", "face_ms"),
                "average_face_ms": max_metric("average_face_ms"),
                "current_render_ms": max_metric("current_render_ms", "render_ms"),
                "average_render_ms": max_metric("average_render_ms"),
                "current_other_ms": max_metric("current_other_ms", "other_ms"),
                "average_other_ms": max_metric("average_other_ms"),
                "visible_faces": total_faces,
                "visible_tracks": total_tracks,
            }
        )
        return aggregate

    def _aggregate_confirmed_inside_labels(self) -> list[str]:
        labels: list[str] = []
        seen: set[str] = set()
        for slot_id in self.CAMERA_SLOT_IDS:
            payload = self.camera_job_payloads.get(slot_id) or {}
            for value in payload.get("confirmed_inside_labels") or []:
                label = str(value or "").strip()
                if label and label not in seen:
                    seen.add(label)
                    labels.append(label)
        return labels

    def _set_metric_mode(self, mode: str) -> None:
        if mode == "preview":
            self.metric_source_fps_title.setText("Display FPS")
            self.metric_unique_fps_title.setText("Fresh FPS")
            self.metric_reported_fps_title.setText("Driver FPS")
            return
        self.metric_source_fps_title.setText("AI Used FPS")
        self.metric_unique_fps_title.setText("AI Unique FPS")
        self.metric_reported_fps_title.setText("Driver FPS")

    def _set_focus_hint(self) -> None:
        if self.focused_stream_slot == self.ALL_STREAMS_FOCUS:
            stream_count = len(self.active_camera_job_ids) or sum(1 for metrics in self.preview_metrics_by_slot.values() if metrics)
            suffix = f" ({stream_count} streams)" if stream_count > 1 else ""
            self.camera_hint.setText(
                f"Focused stream: All streams{suffix}. Totals show combined camera/AI intake; focus Camera A or B for enrollment and per-stream drilldown."
            )
            self.metrics_focus_hint.setText(
                "All streams: FPS totals are summed; latency and work split show the slowest active stream."
            )
            return
        focused_camera = self._selected_camera(self.focused_stream_slot)
        if focused_camera is not None:
            self.camera_hint.setText(
                f"Focused stream: Camera {self.focused_stream_slot} ({focused_camera['name']}). "
                "Use Focus Stream to drive diagnostics and enrollment."
            )
        self.metrics_focus_hint.setText("Focused stream: detailed metrics follow the selected camera.")

    def _sync_focused_stream(self) -> None:
        selected_slot = self.stream_focus_combo.currentData()
        if selected_slot == self.ALL_STREAMS_FOCUS:
            self.focused_stream_slot = self.ALL_STREAMS_FOCUS
        elif selected_slot in self.CAMERA_SLOT_IDS:
            self.focused_stream_slot = str(selected_slot)
        else:
            self.focused_stream_slot = "A"
        if self.active_camera_job_ids:
            if len(self.active_camera_job_ids) > 1 and self.focused_stream_slot == self.ALL_STREAMS_FOCUS:
                aggregate_metrics = self._aggregate_camera_payloads()
                self.current_job_id = None
                self.current_job_payload = None
                self._set_metric_mode("run")
                self._update_tracks([])
                self._update_events([], confirmed_inside_labels=self._aggregate_confirmed_inside_labels())
                self._update_metrics(aggregate_metrics)
                self.frame_summary.setText("All streams")
                self._set_focus_hint()
            else:
                if self.focused_stream_slot not in self.active_camera_job_ids:
                    self.focused_stream_slot = next(iter(self.active_camera_job_ids))
                    focus_index = self.stream_focus_combo.findData(self.focused_stream_slot)
                    if focus_index >= 0:
                        self.stream_focus_combo.setCurrentIndex(focus_index)
                focused_payload = self.camera_job_payloads.get(self.focused_stream_slot)
                self.current_job_id = self.active_camera_job_ids.get(self.focused_stream_slot)
                self.current_job_payload = focused_payload
                if focused_payload is not None:
                    self._set_metric_mode("run")
                    self._update_metrics(focused_payload.get("metrics") or {})
                    self._update_tracks(focused_payload.get("tracks") or [])
                    self._update_events(
                        focused_payload.get("events") or [],
                        focused_payload.get("reconciled_entry_events") or [],
                        focused_payload.get("passage_decision"),
                        focused_payload.get("entry_shadow_confirmation"),
                        focused_payload.get("confirmed_inside_labels"),
                    )
                    self.frame_summary.setText(self.stage_meta_labels[self.focused_stream_slot].text())
                    self._set_focus_hint()
        elif self.preview_active:
            if self.focused_stream_slot == self.ALL_STREAMS_FOCUS and any(self.preview_metrics_by_slot.values()):
                aggregate_metrics = {}
                payloads = [metrics for metrics in self.preview_metrics_by_slot.values() if metrics]
                if payloads:
                    aggregate_metrics = dict(payloads[0])
                    aggregate_metrics["current_source_fps"] = sum(
                        _coerce_float(metrics.get("current_source_fps", metrics.get("source_fps"))) or 0.0
                        for metrics in payloads
                    )
                    aggregate_metrics["current_unique_fps"] = sum(
                        _coerce_float(metrics.get("current_unique_fps", metrics.get("unique_fps"))) or 0.0
                        for metrics in payloads
                    )
                    aggregate_metrics["source_fps"] = sum(
                        _coerce_float(metrics.get("source_fps")) or 0.0
                        for metrics in payloads
                    )
                    aggregate_metrics["unique_fps"] = sum(
                        _coerce_float(metrics.get("unique_fps")) or 0.0
                        for metrics in payloads
                    )
                    aggregate_metrics["current_reported_source_fps"] = sum(
                        _coerce_float(metrics.get("current_reported_source_fps", metrics.get("reported_source_fps"))) or 0.0
                        for metrics in payloads
                    )
                    aggregate_metrics["reported_source_fps"] = sum(
                        _coerce_float(metrics.get("reported_source_fps")) or 0.0
                        for metrics in payloads
                    )
                self._set_metric_mode("preview")
                self._update_metrics(aggregate_metrics)
                self.frame_summary.setText("All preview streams")
                self._set_focus_hint()
            else:
                if not (self.preview_metrics_by_slot.get(self.focused_stream_slot) or {}):
                    for slot_id in self.CAMERA_SLOT_IDS:
                        if self.preview_metrics_by_slot.get(slot_id):
                            self.focused_stream_slot = slot_id
                            self.stream_focus_combo.setCurrentIndex(self.stream_focus_combo.findData(slot_id))
                            break
                self._set_metric_mode("preview")
                self._update_metrics(self.preview_metrics_by_slot.get(self.focused_stream_slot) or {})
                if self.focused_stream_slot in self.stage_meta_labels:
                    self.frame_summary.setText(self.stage_meta_labels[self.focused_stream_slot].text())
                else:
                    self.frame_summary.setText("All preview streams")
                self._set_focus_hint()
        self._sync_camera_ui_state()

    def _preview_selected_camera(self, _slot_id: str) -> None:
        if self.external_engine_mode:
            self._tick_external_engine()
            return
        if (
            self.source_mode.currentText() != "Camera"
            or self.current_job_id is not None
            or self.active_camera_job_ids
            or self.stopping_camera_job_ids
        ):
            return
        selected_cameras = self._selected_cameras_for_run()
        self.preview_active = bool(selected_cameras)
        if not self.preview_active:
            self._stop_camera_preview()
            return
        self._sync_preview_workers(selected_cameras)
        self._apply_display_timer_policy()
        if not self.preview_timer.isActive():
            self.preview_timer.start()
        self._tick_camera_preview()
        self._sync_camera_ui_state()

    def _sync_preview_workers(self, selected_cameras: dict[str, dict] | None = None) -> None:
        desired = selected_cameras or self._selected_cameras_for_run()
        desired_by_slot = {slot_id: int(camera["index"]) for slot_id, camera in desired.items()}
        slots_by_camera_index: dict[int, list[str]] = {}
        for slot_id, camera_index in desired_by_slot.items():
            slots_by_camera_index.setdefault(camera_index, []).append(slot_id)
        owner_slots = {slots[0] for slots in slots_by_camera_index.values() if slots}
        with self.preview_state_lock:
            self.preview_slots_by_camera_index = {
                camera_index: tuple(slots) for camera_index, slots in slots_by_camera_index.items()
            }
            for slot_id in self.CAMERA_SLOT_IDS:
                desired_index = desired_by_slot.get(slot_id)
                if self.preview_camera_index_by_slot.get(slot_id) == desired_index:
                    continue
                self.preview_camera_index_by_slot[slot_id] = desired_index
                self.preview_freshness_by_slot[slot_id] = _PreviewFreshnessMonitor()
                self.preview_payloads_by_slot[slot_id] = None
                self.preview_errors_by_slot[slot_id] = None
                self.preview_last_seen_sequence_by_slot[slot_id] = None
                self.preview_frame_times_by_slot[slot_id].clear()
                self.preview_last_text_update_time_by_slot[slot_id] = None

        for slot_id, worker in list(self.preview_workers_by_slot.items()):
            desired_index = desired_by_slot.get(slot_id)
            if slot_id in owner_slots and desired_index is not None and desired_index == worker.get("camera_index"):
                continue
            self._stop_preview_worker(slot_id)

        for slot_id, camera_index in desired_by_slot.items():
            if slot_id not in owner_slots:
                continue
            existing = self.preview_workers_by_slot.get(slot_id)
            if existing is not None and existing.get("camera_index") == camera_index:
                continue
            stop_event = threading.Event()
            worker = {
                "camera_index": camera_index,
                "stop_event": stop_event,
                "sequence": 0,
            }
            thread = threading.Thread(
                target=self._preview_worker_loop,
                args=(slot_id, camera_index, stop_event),
                daemon=True,
            )
            worker["thread"] = thread
            self.preview_workers_by_slot[slot_id] = worker
            with self.preview_state_lock:
                for target_slot_id in self.preview_slots_by_camera_index.get(camera_index, (slot_id,)):
                    self.preview_freshness_by_slot[target_slot_id] = _PreviewFreshnessMonitor()
                    self.preview_payloads_by_slot[target_slot_id] = None
                    self.preview_errors_by_slot[target_slot_id] = None
                    self.preview_last_seen_sequence_by_slot[target_slot_id] = None
                    self.preview_frame_times_by_slot[target_slot_id].clear()
                    self.preview_last_text_update_time_by_slot[target_slot_id] = None
            thread.start()

    def _preview_worker_loop(self, slot_id: str, camera_index: int, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                payload = self.runtime.preview_camera(camera_index)
            except Exception as exc:  # pragma: no cover - UI/runtime surface
                with self.preview_state_lock:
                    self.preview_payloads_by_slot[slot_id] = None
                    self.preview_errors_by_slot[slot_id] = str(exc)
                break

            with self.preview_state_lock:
                worker = self.preview_workers_by_slot.get(slot_id)
                if worker is None or worker.get("camera_index") != camera_index:
                    break
                frame_timestamp_ms = payload.get("frame_timestamp_ms")
                target_slots = self.preview_slots_by_camera_index.get(camera_index, (slot_id,))
                timestamp_ms = float(frame_timestamp_ms) if frame_timestamp_ms is not None else (time.perf_counter() * 1000.0)
                sequence = int(worker.get("sequence", 0))
                owner_freshness = self.preview_freshness_by_slot[slot_id].update(
                    payload["frame"],
                    timestamp_ms,
                    frame_sequence=payload.get("frame_sequence"),
                )
                if not bool(owner_freshness.get("is_repeated")):
                    sequence += 1
                worker["sequence"] = sequence
                for target_slot_id in target_slots:
                    if target_slot_id == slot_id:
                        freshness = owner_freshness
                    else:
                        freshness = self.preview_freshness_by_slot[target_slot_id].update(
                            payload["frame"],
                            timestamp_ms,
                            frame_sequence=payload.get("frame_sequence"),
                        )
                    self.preview_payloads_by_slot[target_slot_id] = {
                        **payload,
                        **freshness,
                        "_preview_sequence": sequence,
                    }
                    self.preview_errors_by_slot[target_slot_id] = None
            if bool(owner_freshness.get("is_repeated")):
                reported_fps = payload.get("fps")
                if reported_fps is not None:
                    try:
                        time.sleep(min(0.02, max(0.001, 1.0 / float(reported_fps))))
                    except (TypeError, ValueError, ZeroDivisionError):
                        time.sleep(0.01)
                else:
                    time.sleep(0.01)

    def _stop_preview_worker(self, slot_id: str) -> None:
        worker = self.preview_workers_by_slot.pop(slot_id, None)
        if worker is not None:
            stop_event = worker.get("stop_event")
            if isinstance(stop_event, threading.Event):
                stop_event.set()
            thread = worker.get("thread")
            if isinstance(thread, threading.Thread):
                thread.join(timeout=1.0)
            camera_index = worker.get("camera_index")
            if isinstance(camera_index, int):
                self.runtime.stop_camera_preview(camera_index)
        with self.preview_state_lock:
            self.preview_freshness_by_slot[slot_id] = _PreviewFreshnessMonitor()
            self.preview_payloads_by_slot[slot_id] = None
            self.preview_errors_by_slot[slot_id] = None
            self.preview_last_seen_sequence_by_slot[slot_id] = None
            self.preview_camera_index_by_slot[slot_id] = None
        self.preview_metrics_by_slot[slot_id] = {}
        self.preview_frame_times_by_slot[slot_id].clear()
        self.preview_last_text_update_time_by_slot[slot_id] = None

    def _tick_camera_preview(self) -> None:
        if not self.preview_active or self.current_job_id is not None or self.active_camera_job_ids:
            return
        self._sync_preview_workers()
        any_preview = False
        metrics_ui_due = False
        tick_now = time.perf_counter()
        preview_stream_count = max(1, len(self._selected_cameras_for_run()))
        for slot_id in self.CAMERA_SLOT_IDS:
            camera = self._selected_camera(slot_id)
            if camera is None:
                self.preview_metrics_by_slot[slot_id] = {}
                self.stage_meta_labels[slot_id].setText("Primary feed idle" if slot_id == "A" else "Second feed disabled")
                self.stage_labels[slot_id].setText("SELECT CAMERA" if slot_id == "A" else "ADD SECOND CAMERA")
                continue
            any_preview = True
            with self.preview_state_lock:
                payload = self.preview_payloads_by_slot.get(slot_id)
                preview_error = self.preview_errors_by_slot.get(slot_id)
            if payload is None:
                self.preview_metrics_by_slot[slot_id] = {}
                if preview_error:
                    self.camera_slot_hints[slot_id].setText(f"Preview failed for camera {camera['index']}: {preview_error}")
                    self.stage_meta_labels[slot_id].setText(f"Camera {slot_id} preview failed")
                    self.stage_labels[slot_id].setText("PREVIEW FAILED")
                else:
                    self.camera_slot_hints[slot_id].setText(
                        f"Opening {camera['name']} on index {camera['index']}..."
                    )
                    self.stage_meta_labels[slot_id].setText(f"Camera {slot_id} preview starting")
                    self.stage_labels[slot_id].setText("STARTING PREVIEW")
                continue
            sequence = int(payload.get("_preview_sequence") or 0)
            rendered_frame = False
            if sequence != self.preview_last_seen_sequence_by_slot.get(slot_id):
                if self._should_render_slot(
                    slot_id,
                    self.preview_last_render_time_by_slot,
                    stream_count=preview_stream_count,
                    now=tick_now,
                ):
                    frame_times = self.preview_frame_times_by_slot[slot_id]
                    frame_times.append(tick_now)
                    cutoff = tick_now - 1.5
                    self.preview_frame_times_by_slot[slot_id] = [stamp for stamp in frame_times if stamp >= cutoff]
                    self._set_stage_from_frame(payload["frame"], slot_id=slot_id)
                    self.preview_last_seen_sequence_by_slot[slot_id] = sequence
                    rendered_frame = True
            frame_times = self.preview_frame_times_by_slot[slot_id]
            preview_fps = None
            current_preview_fps = None
            if len(frame_times) >= 2:
                duration = frame_times[-1] - frame_times[0]
                if duration > 0:
                    preview_fps = (len(frame_times) - 1) / duration
                latest_delta = frame_times[-1] - frame_times[-2]
                if latest_delta > 0:
                    current_preview_fps = 1.0 / latest_delta
            metrics = {
                "current_source_fps": current_preview_fps,
                "source_fps": preview_fps,
                "current_reported_source_fps": payload["fps"],
                "reported_source_fps": payload["fps"],
                "current_unique_fps": payload.get("current_unique_fps"),
                "unique_fps": payload.get("unique_fps"),
                "current_processed_fps": None,
                "processed_fps": None,
                "last_processing_ms": None,
                "average_processing_ms": None,
                "dropped_frames": None,
                "repeated_frames": payload.get("repeated_frames"),
                "repeat_ratio": payload.get("repeat_ratio"),
                "max_repeat_run": payload.get("max_repeat_run"),
                "source_width": payload["width"],
                "source_height": payload["height"],
                "source_backend": payload.get("backend"),
                "source_fourcc": payload.get("fourcc"),
                "requested_width": payload.get("requested_width"),
                "requested_height": payload.get("requested_height"),
                "requested_fps": payload.get("requested_fps"),
                "requested_backend": payload.get("requested_backend"),
                "requested_fourcc": payload.get("requested_fourcc"),
            }
            self.preview_metrics_by_slot[slot_id] = metrics
            sample_fps_label = "?" if preview_fps is None else f"{preview_fps:.1f}"
            reported_fps_label = "?" if payload["fps"] is None else f"{payload['fps']:.1f}"
            backend_label = payload.get("backend") or "unknown"
            fourcc_label = payload.get("fourcc") or "?"
            last_text_update = self.preview_last_text_update_time_by_slot.get(slot_id)
            should_update_text = (
                last_text_update is None
                or tick_now - last_text_update >= 0.25
            )
            if should_update_text:
                self.preview_last_text_update_time_by_slot[slot_id] = tick_now
                metrics_ui_due = True
                self.camera_slot_hints[slot_id].setText(
                    f"Camera {slot_id}: {camera['name']} | {payload['width']}x{payload['height']} | "
                    f"display {sample_fps_label} FPS | fresh {format_metric_value(payload.get('current_unique_fps', payload.get('unique_fps')), decimals=1)} | "
                    f"driver {reported_fps_label} FPS | {backend_label}/{fourcc_label}"
                )
                self.stage_meta_labels[slot_id].setText(
                    f"{camera['name']} | {payload['width']}x{payload['height']} | display {sample_fps_label} FPS | "
                    f"fresh {format_metric_value(payload.get('current_unique_fps', payload.get('unique_fps')), decimals=1)} | "
                    f"driver {reported_fps_label} FPS | {backend_label}/{fourcc_label}"
                )
        self.preview_active = any_preview
        if not any_preview:
            self._stop_camera_preview()
            return
        if self.focused_stream_slot != self.ALL_STREAMS_FOCUS and not (self.preview_metrics_by_slot.get(self.focused_stream_slot) or {}):
            for slot_id in self.CAMERA_SLOT_IDS:
                if self.preview_metrics_by_slot.get(slot_id):
                    self.focused_stream_slot = slot_id
                    self.stream_focus_combo.setCurrentIndex(self.stream_focus_combo.findData(slot_id))
                    break
        if metrics_ui_due:
            self._set_metric_mode("preview")
            if self.focused_stream_slot == self.ALL_STREAMS_FOCUS:
                self._sync_focused_stream()
            else:
                focused_metrics = self.preview_metrics_by_slot.get(self.focused_stream_slot) or {}
                self._update_metrics(focused_metrics)
                self._set_focus_hint()
                self.frame_summary.setText(self.stage_meta_labels[self.focused_stream_slot].text())
            self._sync_camera_ui_state()

    @staticmethod
    def _external_track_payload(track: dict[str, Any]) -> dict[str, Any]:
        """Fill optional live-track fields expected by the desktop tables."""
        return {
            "track_id": track.get("track_id", -1),
            "bbox": track.get("bbox"),
            "label": track.get("label") or "Unknown",
            "is_known": bool(track.get("is_known")),
            "candidate_score": track.get("candidate_score"),
            "decision_status": track.get("decision_status") or "unknown",
            "decision_label": track.get("decision_label"),
            "decision_score": track.get("decision_score"),
            "decision_reason": track.get("decision_reason") or "",
            "face_match_status": track.get("face_match_status") or "unknown",
            "face_bbox": track.get("face_bbox"),
            "face_rejection_reason": track.get("face_rejection_reason") or "",
            "sample_state": track.get("sample_state") or "idle",
            "face_hits": int(track.get("face_hits") or 0),
            "face_checks": int(track.get("face_checks") or 0),
            "enrollment_session": track.get("enrollment_session"),
        }

    def _tick_external_engine(self) -> None:
        now = time.monotonic()
        status_refreshed = False
        if now - self._last_external_status_read >= self._external_status_read_interval:
            self.external_engine_status = read_status(
                ipc_dir=self.ipc_dir,
                max_age_seconds=EXTERNAL_ENGINE_STALE_SECONDS,
            )
            self._last_external_status_read = now
            status_refreshed = True
        status = self.external_engine_status
        if self._external_engine_transition is not None:
            transition_age = now - self._external_engine_transition_started
            if self._external_engine_transition == "stopping":
                if status is None or status.get("state") not in {"starting", "running"} or transition_age >= 6.0:
                    self._external_engine_transition = None
                    self.run_toggle_button.setEnabled(True)
            elif self._external_engine_transition == "starting":
                if (status is not None and status.get("state") == "running") or transition_age >= 6.0:
                    self._external_engine_transition = None
                    self.run_toggle_button.setEnabled(True)

        if status is None or status.get("state") not in {"starting", "running"}:
            if status_refreshed:
                state = "OFFLINE" if status is None else str(status.get("state") or "offline").upper()
                self.status_chip.setText(state)
                self.status_message.setText("Detached pipeline is offline; the operator UI will reconnect automatically")
                if self._external_engine_transition is None:
                    self.run_toggle_button.setText("▶  START ENGINE")
                    self.run_toggle_button.setObjectName("primaryBtn")
                    self.run_toggle_button.setStyleSheet("")
                    self.run_toggle_button.setEnabled(True)
                for slot_id in self.CAMERA_SLOT_IDS:
                    self.stage_meta_labels[slot_id].setText(f"Camera {slot_id}: engine offline")
                    self.stage_labels[slot_id].setText("PIPELINE OFFLINE")
            return

        if self._external_engine_transition is None:
            self.run_toggle_button.setText("■  TERMINATE ENGINE")
            self.run_toggle_button.setObjectName("dangerBtn")
            self.run_toggle_button.setStyleSheet("")
            self.run_toggle_button.setEnabled(True)

        jobs = status.get("jobs") or {}
        if status_refreshed:
            cameras = [
                payload.get("camera")
                for slot_id in self.CAMERA_SLOT_IDS
                for payload in [jobs.get(slot_id) or {}]
                if isinstance(payload.get("camera"), dict)
            ]
            discovered_indices = {int(camera["index"]) for camera in cameras if camera.get("index") is not None}
            current_indices = {int(camera["index"]) for camera in self.current_camera_devices}
            if discovered_indices and discovered_indices != current_indices:
                self._populate_camera_list(cameras)
            engine_ready = status.get("state") == "running"
            running_count = sum(1 for payload in jobs.values() if payload.get("status") == "running")
            self.status_chip.setText(
                f"RUNNING x{running_count}" if engine_ready else "STARTING"
            )
            self.status_message.setText("Attached to the standalone Jetson pipeline")
        combined_inside: list[str] = []
        for slot_id in self.CAMERA_SLOT_IDS:
            payload = jobs.get(slot_id) or {}
            metrics = payload.get("metrics") or {}
            tracks = [self._external_track_payload(track) for track in payload.get("tracks") or []]
            for label in payload.get("confirmed_inside_labels") or []:
                if label not in combined_inside:
                    combined_inside.append(label)
            frame = self.external_preview_readers[slot_id].read(
                after_sequence=self.external_preview_sequences[slot_id]
            )
            if frame is not None and frame.age_seconds <= EXTERNAL_ENGINE_STALE_SECONDS:
                self.external_preview_sequences[slot_id] = frame.sequence
                if self._should_render_slot(
                    slot_id,
                    self.live_last_render_time_by_slot,
                    stream_count=max(1, len(jobs)),
                    now=now,
                ):
                    self._set_stage_from_frame(frame.frame, slot_id=slot_id)
            if status_refreshed:
                camera = payload.get("camera") or {}
                camera_name = camera.get("name") or f"Camera {slot_id}"
                processed_fps = metrics.get("current_processed_fps", metrics.get("processed_fps"))
                width = metrics.get("source_width")
                height = metrics.get("source_height")
                parts = [str(payload.get("status") or "starting").upper()]
                if width and height:
                    parts.append(f"{width}x{height}")
                if processed_fps is not None:
                    parts.append(f"AI {float(processed_fps):.1f} FPS")
                self.stage_meta_labels[slot_id].setText(f"{camera_name} | " + " | ".join(parts))
                self.camera_job_payloads[slot_id] = {
                    **payload,
                    "metrics": metrics,
                    "tracks": tracks,
                }

        if not status_refreshed:
            return
        if self.focused_stream_slot in self.CAMERA_SLOT_IDS:
            focused = self.camera_job_payloads.get(self.focused_stream_slot) or {}
            self._update_metrics(focused.get("metrics") or {})
            self._update_tracks(focused.get("tracks") or [])
            self._update_events(
                focused.get("events") or [],
                focused.get("reconciled_entry_events") or [],
                focused.get("passage_decision"),
                focused.get("entry_shadow_confirmation"),
                combined_inside,
            )
        else:
            self._update_tracks([])
            self._update_events([], confirmed_inside_labels=combined_inside)
            self._update_metrics(self._aggregate_camera_payloads())
        self._set_metric_mode("run")

    def _tick_live_stage(self) -> None:
        if self.external_engine_mode:
            self._tick_external_engine()
            return
        if not self.active_camera_job_ids:
            return
        stream_count = max(1, len(self.active_camera_job_ids))
        now = time.perf_counter()
        for slot_id, job_id in list(self.active_camera_job_ids.items()):
            payload = self.camera_job_payloads.get(slot_id)
            if payload is None or payload.get("status") != "running":
                continue
            try:
                stage_payload = self.runtime.get_latest_stage_frame(job_id)
            except KeyError:
                continue
            frame_index = int(stage_payload.get("frame_index", -1))
            if self.live_last_seen_stage_frame_index_by_slot.get(slot_id) == frame_index:
                continue
            if not self._should_render_slot(
                slot_id,
                self.live_last_render_time_by_slot,
                stream_count=stream_count,
                now=now,
            ):
                continue
            self.live_last_seen_stage_frame_index_by_slot[slot_id] = frame_index
            frame = stage_payload.get("frame")
            self._set_stage_from_frame(frame, slot_id=slot_id)

    def _stop_camera_preview(self) -> None:
        self.preview_active = False
        for slot_id in self.CAMERA_SLOT_IDS:
            self._stop_preview_worker(slot_id)
        if self.preview_timer.isActive():
            self.preview_timer.stop()
        self._set_metric_mode("run" if self.active_camera_job_ids or self.current_job_id is not None else "idle")
        if not self.active_camera_job_ids and self.current_job_id is None:
            self.diagnostic_history.clear()
            self.diagnostic_history_key = None
            self._update_metrics({})
        self._sync_camera_ui_state()

    def _pick_video_file(self) -> None:
        path = _choose_file(self, caption="Choose benchmark clip", filter_text="Video Files (*.mp4 *.mov *.avi *.mkv)")
        if path is None:
            return
        self.current_video_path = path
        self.video_path_label.setText(Path(path).name)

    def _build_run_config(self) -> dict:
        preset = self._selected_preset()
        if preset is None:
            raise ValueError("Choose a preset first")
        base_config = default_config_payload()
        if self.runtime.config_path is not None and self.runtime.config_path.exists():
            try:
                base_config = json.loads(self.runtime.config_path.read_text(encoding="utf-8"))
            except Exception:
                base_config = default_config_payload()
        return build_run_config_from_preset(
            preset["config"],
            base_config=base_config,
            person_confidence=self.person_confidence.value(),
            hold_threshold=self.hold_threshold.value(),
            match_threshold=self.match_threshold.value(),
            match_margin=self.match_margin.value(),
            min_face_size=self.min_face_size.value(),
            face_check_interval=self.face_check_interval.value(),
            use_enrollment_memory=self.use_enrollment_memory.isChecked(),
        )

    @staticmethod
    def _systemd_cmd_env() -> dict[str, str]:
        env = dict(os.environ)
        uid = os.getuid() if hasattr(os, "getuid") else 1000
        if "XDG_RUNTIME_DIR" not in env:
            env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
        if "DBUS_SESSION_BUS_ADDRESS" not in env:
            bus_path = Path(f"/run/user/{uid}/bus")
            if bus_path.exists():
                env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus_path}"
        return env

    def _has_systemd_engine(self) -> bool:
        import shutil
        if not shutil.which("systemctl"):
            return False
        try:
            res = subprocess.run(
                ["systemctl", "--user", "is-active", "smartcampus-engine.service"],
                capture_output=True,
                text=True,
                timeout=1.5,
                env=self._systemd_cmd_env(),
            )
            return res.returncode in (0, 3)
        except Exception:
            return False

    def _toggle_run(self) -> None:
        if self.external_engine_mode or self.external_engine_status is not None or self._has_systemd_engine():
            self._handle_external_engine_control()
            return
        if self.stopping_camera_job_ids or self.stopping_job_id is not None:
            return
        if self.active_camera_job_ids or self.current_job_id is not None:
            self._stop_run()
        else:
            self._start_run()

    def _is_systemd_engine_running(self) -> bool:
        import shutil
        if not shutil.which("systemctl"):
            return False
        try:
            res = subprocess.run(
                ["systemctl", "--user", "is-active", "smartcampus-engine.service"],
                capture_output=True,
                text=True,
                timeout=1.5,
                env=self._systemd_cmd_env(),
            )
            return res.stdout.strip() in {"active", "activating"}
        except Exception:
            return False

    def _handle_external_engine_control(self) -> None:
        status = self.external_engine_status
        if status is not None:
            is_running = status.get("state") in {"starting", "running"}
        else:
            is_running = self._is_systemd_engine_running()
        if is_running:
            self._external_engine_transition = "stopping"
            self._external_engine_transition_started = time.monotonic()
            self.status_chip.setText("STOPPING")
            self.status_message.setText("Stopping smartcampus-engine.service...")
            self.run_toggle_button.setText("⏳ STOPPING ENGINE...")
            self.run_toggle_button.setEnabled(False)
            subprocess.Popen(
                ["systemctl", "--user", "stop", "smartcampus-engine.service"],
                env=self._systemd_cmd_env(),
            )
        else:
            self._external_engine_transition = "starting"
            self._external_engine_transition_started = time.monotonic()
            self.status_chip.setText("STARTING")
            self.status_message.setText("Starting smartcampus-engine.service...")
            self.run_toggle_button.setText("⏳ STARTING ENGINE...")
            self.run_toggle_button.setEnabled(False)
            subprocess.Popen(
                ["systemctl", "--user", "start", "smartcampus-engine.service"],
                env=self._systemd_cmd_env(),
            )

    def _set_run_button_running(self) -> None:
        self.run_toggle_button.setText("■  TERMINATE")
        self.run_toggle_button.setObjectName("dangerBtn")
        self.run_toggle_button.setStyleSheet("")

    def _set_run_button_starting(self) -> None:
        self.run_toggle_button.setText("■  TERMINATE")
        self.run_toggle_button.setObjectName("dangerBtn")
        self.run_toggle_button.setStyleSheet("")

    def _set_run_button_idle(self) -> None:
        self.run_toggle_button.setText("▶  INITIATE")
        self.run_toggle_button.setObjectName("primaryBtn")
        self.run_toggle_button.setStyleSheet("")

    def _reset_camera_run_state(self) -> None:
        self.active_camera_job_ids = {}
        self.stopping_camera_job_ids = {}
        self.camera_job_payloads = {}
        self.live_last_seen_stage_frame_index_by_slot = {
            slot: None for slot in self.CAMERA_SLOT_IDS
        }
        self.live_last_render_time_by_slot = {
            slot: None for slot in self.CAMERA_SLOT_IDS
        }
        self.current_job_id = None
        self.current_job_payload = None
        self.status_chip.setText("IDLE")
        self.diagnostic_history.clear()
        self.diagnostic_history_key = None
        self._set_metric_mode("idle")
        self._set_run_button_idle()

    def _start_run(self) -> None:
        try:
            config = self._build_run_config()
            if self.source_mode.currentText() == "Video":
                if not self.current_video_path:
                    raise ValueError("Choose a clip first")
                payload = self.runtime.create_video_job(self.current_video_path, config)
            else:
                selected_cameras = self._selected_cameras_for_run()
                if not selected_cameras:
                    raise ValueError("Choose at least one camera")
                self.status_chip.setText("STARTING")
                self._set_run_button_starting()
                QApplication.processEvents()
                self._stop_camera_preview()
                self.active_camera_job_ids = {}
                self.camera_job_payloads = {}
                self.live_last_seen_stage_frame_index_by_slot = {
                    slot: None for slot in self.CAMERA_SLOT_IDS
                }
                self.live_last_render_time_by_slot = {
                    slot: None for slot in self.CAMERA_SLOT_IDS
                }
                if len(selected_cameras) == 2 and hasattr(self.runtime, "create_camera_job_pair"):
                    pair_payload = self.runtime.create_camera_job_pair(
                        {slot_id: int(camera["index"]) for slot_id, camera in selected_cameras.items()},
                        config,
                    )
                    for slot_id, payload in (pair_payload.get("jobs") or {}).items():
                        self.active_camera_job_ids[slot_id] = payload["job_id"]
                else:
                    for slot_id, camera in selected_cameras.items():
                        payload = self.runtime.create_camera_job(int(camera["index"]), config)
                        self.active_camera_job_ids[slot_id] = payload["job_id"]
                self.focused_stream_slot = (
                    self.ALL_STREAMS_FOCUS if len(self.active_camera_job_ids) > 1 else next(iter(self.active_camera_job_ids))
                )
                self.stream_focus_combo.setCurrentIndex(self.stream_focus_combo.findData(self.focused_stream_slot))
                self.current_job_id = None if self.focused_stream_slot == self.ALL_STREAMS_FOCUS else self.active_camera_job_ids[self.focused_stream_slot]
                self.current_job_payload = None
                self.frame_history = []
                self.frame_cache.clear()
                self.frame_slider.setEnabled(False)
                self.status_chip.setText(f"RUNNING x{len(self.active_camera_job_ids)}")
                self._set_run_button_running()
                started = ", ".join(f"{slot_id}:{job_id}" for slot_id, job_id in self.active_camera_job_ids.items())
                self._show_info(f"Started camera jobs {started}")
                self._sync_camera_ui_state()
                return
        except Exception as exc:  # pragma: no cover - UI surface
            if self.source_mode.currentText() == "Camera":
                self._reset_camera_run_state()
                self._preview_selected_camera("A")
            self._show_error(str(exc))
            return

        self.current_job_id = payload["job_id"]
        self.current_job_payload = None
        self.frame_history = []
        self.frame_cache.clear()
        self.frame_slider.setEnabled(False)
        self.status_chip.setText(payload["status"].upper())
        self._set_run_button_running()
        self._show_info(f"Started job {self.current_job_id}")

    def _stop_run(self) -> None:
        if self.active_camera_job_ids:
            stopping_jobs: dict[str, str] = {}
            for slot_id, job_id in list(self.active_camera_job_ids.items()):
                try:
                    self.runtime.stop_job(job_id)
                except KeyError:
                    continue
                stopping_jobs[slot_id] = job_id
            self.stopping_camera_job_ids = stopping_jobs
            self.active_camera_job_ids = {}
            self.camera_job_payloads = {}
            self.live_last_seen_stage_frame_index_by_slot = {
                slot: None for slot in self.CAMERA_SLOT_IDS
            }
            self.live_last_render_time_by_slot = {
                slot: None for slot in self.CAMERA_SLOT_IDS
            }
            self.current_job_id = None
            self.current_job_payload = None
            self.status_chip.setText("STOPPING")
            self._set_metric_mode("idle")
            self._set_run_button_idle()
            self._show_info(
                "Stopping camera jobs " + ", ".join(f"{slot}:{job_id}" for slot, job_id in stopping_jobs.items())
            )
            self._sync_camera_ui_state()
            return
        if self.current_job_id is None:
            return
        stopping_job_id = self.current_job_id
        try:
            payload = self.runtime.stop_job(stopping_job_id)
            self.stopping_job_id = stopping_job_id
            self.current_job_id = None
            self.current_job_payload = None
            self.status_chip.setText(payload["status"].upper())
            self._set_metric_mode("idle")
            self._set_run_button_idle()
            self._show_info(f"Stopping job {stopping_job_id}")
        except KeyError as exc:
            self._show_error(str(exc))

    def _refresh_camera_job_group(self) -> None:
        running_payloads: dict[str, dict] = {}
        finished_running: list[tuple[str, dict]] = []
        finished_stopping: list[tuple[str, dict]] = []
        terminal_mode_retry = False

        for slot_id, job_id in list(self.active_camera_job_ids.items()):
            try:
                payload = self.runtime.get_job(job_id)
            except KeyError:
                continue
            self.camera_job_payloads[slot_id] = payload
            running_payloads[slot_id] = payload
            self._set_camera_slot_run_hint(slot_id, self._selected_camera(slot_id), payload)
            metrics = payload.get("metrics") or {}
            width = metrics.get("source_width")
            height = metrics.get("source_height")
            ai_fresh_fps = metrics.get("ai_input_unique_fps", metrics.get("unique_fps"))
            capture_fresh_fps = metrics.get("capture_unique_fps")
            processed_fps = metrics.get("processed_fps")
            status = str(payload.get("status") or "unknown").upper()
            summary_parts = [status]
            if width and height:
                summary_parts.append(f"{width}x{height}")
            if capture_fresh_fps is not None:
                summary_parts.append(f"camera fresh {capture_fresh_fps:.1f} FPS")
            if ai_fresh_fps is not None:
                summary_parts.append(f"AI fresh {ai_fresh_fps:.1f} FPS")
            if processed_fps is not None:
                processing_ms = 1000.0 / processed_fps if processed_fps > 0 else None
                if processing_ms is not None:
                    summary_parts.append(f"lat {processing_ms:.1f} ms")
            self.stage_meta_labels[slot_id].setText(" | ".join(summary_parts))
            if payload.get("status") in TERMINAL_JOB_STATUSES:
                finished_running.append((slot_id, payload))

        for slot_id, job_id in list(self.stopping_camera_job_ids.items()):
            try:
                payload = self.runtime.get_job(job_id)
            except KeyError:
                self.stopping_camera_job_ids.pop(slot_id, None)
                continue
            if payload.get("status") in TERMINAL_JOB_STATUSES:
                finished_stopping.append((slot_id, payload))

        if self.active_camera_job_ids:
            if len(self.active_camera_job_ids) > 1 and self.focused_stream_slot == self.ALL_STREAMS_FOCUS:
                focused_job_id = None
                focused_payload = None
            else:
                if self.focused_stream_slot not in self.active_camera_job_ids:
                    self.focused_stream_slot = next(iter(self.active_camera_job_ids))
                    self.stream_focus_combo.setCurrentIndex(self.stream_focus_combo.findData(self.focused_stream_slot))
                focused_job_id = self.active_camera_job_ids.get(self.focused_stream_slot)
                focused_payload = self.camera_job_payloads.get(self.focused_stream_slot)
            self.current_job_id = focused_job_id
            self.current_job_payload = focused_payload
            if self.focused_stream_slot == self.ALL_STREAMS_FOCUS and len(self.active_camera_job_ids) > 1:
                statuses = {
                    str(payload.get("status") or "queued")
                    for payload in self.camera_job_payloads.values()
                }
                label = "STARTING" if statuses and statuses <= {"queued"} else "RUNNING"
                self.status_chip.setText(f"{label} x{len(self.active_camera_job_ids)}")
                if label == "STARTING":
                    self._set_run_button_starting()
                else:
                    self._set_run_button_running()
                self._set_metric_mode("run")
                self._update_tracks([])
                self._update_events([], confirmed_inside_labels=self._aggregate_confirmed_inside_labels())
                self._update_metrics(self._aggregate_camera_payloads())
                self.frame_summary.setText("All streams")
            elif focused_payload is not None:
                statuses = {
                    str(payload.get("status") or "queued")
                    for payload in self.camera_job_payloads.values()
                }
                label = "STARTING" if statuses and statuses <= {"queued"} else "RUNNING"
                self.status_chip.setText(f"{label} x{len(self.active_camera_job_ids)}")
                if label == "STARTING":
                    self._set_run_button_starting()
                else:
                    self._set_run_button_running()
                self._set_metric_mode("run")
                self._update_metrics(focused_payload.get("metrics") or {})
                self._update_tracks(focused_payload.get("tracks") or [])
                self._update_events(
                    focused_payload.get("events") or [],
                    focused_payload.get("reconciled_entry_events") or [],
                    focused_payload.get("passage_decision"),
                    focused_payload.get("entry_shadow_confirmation"),
                    focused_payload.get("confirmed_inside_labels"),
                )
                self.frame_summary.setText(self.stage_meta_labels[self.focused_stream_slot].text())
        elif self.stopping_camera_job_ids:
            self.status_chip.setText("STOPPING")
        else:
            self.current_job_id = None
            self.current_job_payload = None

        for slot_id, payload in running_payloads.items():
            if payload.get("status") not in TERMINAL_JOB_STATUSES:
                continue
            self.active_camera_job_ids.pop(slot_id, None)
            self.camera_job_payloads.pop(slot_id, None)
            self.live_last_seen_stage_frame_index_by_slot[slot_id] = None
            self.live_last_render_time_by_slot[slot_id] = None
            terminal_status = payload.get("status") or "completed"
            if terminal_status == "failed":
                terminal_mode_retry = terminal_mode_retry or self.terminal_mode
                self._show_error(f"Camera {slot_id} failed: {payload.get('error') or 'Run failed'}")
            else:
                self._show_info(f"Camera {slot_id} job {payload.get('job_id')} {terminal_status}")

        for slot_id, payload in finished_stopping:
            self.stopping_camera_job_ids.pop(slot_id, None)
            self.live_last_seen_stage_frame_index_by_slot[slot_id] = None
            self.live_last_render_time_by_slot[slot_id] = None
            terminal_status = payload.get("status") or "completed"
            if terminal_status == "failed":
                self._show_error(f"Camera {slot_id} failed while stopping: {payload.get('error') or 'Run failed'}")

        if not self.active_camera_job_ids and not self.stopping_camera_job_ids:
            self.status_chip.setText("IDLE")
            self._set_metric_mode("idle")
            self._set_run_button_idle()
            if terminal_mode_retry:
                # GPU/TensorRT allocation failures can leave native allocators
                # fragmented even after Python objects are released. A clean
                # process restart is the only trustworthy recovery boundary on
                # the Jetson; systemd restarts terminal mode with fresh memory.
                logger.error("Terminal pipeline failed; exiting for a clean service restart")
                QTimer.singleShot(0, lambda: QApplication.exit(1))
            else:
                self._preview_selected_camera("A")
        self._sync_camera_ui_state()

    def _finalize_active_job(self, payload: dict) -> None:
        terminal_status = payload.get("status") or "completed"
        finished_job_id = self.current_job_id
        source_kind = payload.get("source_kind")
        self.current_job_id = None
        self.current_job_payload = payload
        self.status_chip.setText(terminal_status.upper())
        self._set_metric_mode("idle")
        self._set_run_button_idle()
        if terminal_status == "failed":
            message = payload.get("error") or "Run failed"
            self._show_error(message)
            return
        if finished_job_id:
            self._show_info(f"Job {finished_job_id} {terminal_status}")
        if source_kind == "camera" and self.source_mode.currentText() == "Camera":
            selected_camera = self._selected_camera("A")
            if selected_camera is not None:
                self._preview_selected_camera("A")

    def _finalize_stopping_job(self, payload: dict) -> None:
        terminal_status = payload.get("status") or "completed"
        finished_job_id = self.stopping_job_id
        source_kind = payload.get("source_kind")
        self.stopping_job_id = None
        self.status_chip.setText(terminal_status.upper())
        self._set_metric_mode("idle")
        self._set_run_button_idle()
        if terminal_status == "failed":
            message = payload.get("error") or "Run failed while stopping"
            self._show_error(message)
            return
        if finished_job_id:
            self._show_info(f"Job {finished_job_id} {terminal_status}")
        if source_kind == "camera" and self.source_mode.currentText() == "Camera":
            selected_camera = self._selected_camera("A")
            if selected_camera is not None:
                self._preview_selected_camera("A")

    def _refresh_loop(self) -> None:
        self._refresh_hosted_enrollment_status()
        self._refresh_active_enrollment_if_due()
        self._refresh_benchmarks_if_due()
        if self.external_engine_mode:
            return
        if self.active_camera_job_ids or self.stopping_camera_job_ids:
            self._refresh_camera_job_group()
            return
        watched_job_id = self.current_job_id or self.stopping_job_id
        if watched_job_id is None:
            return
        try:
            payload = self.runtime.get_job(watched_job_id)
        except KeyError:
            if self.current_job_id == watched_job_id:
                self.current_job_id = None
            if self.stopping_job_id == watched_job_id:
                self.stopping_job_id = None
            return
        if self.current_job_id is None:
            if payload["status"] in TERMINAL_JOB_STATUSES:
                self._finalize_stopping_job(payload)
            return
        self.current_job_payload = payload
        self.status_chip.setText(payload["status"])
        self._set_metric_mode("run")
        self._update_metrics(payload.get("metrics") or {})
        self._update_tracks(payload["tracks"])
        self._update_events(
            payload["events"],
            payload.get("reconciled_entry_events") or [],
            payload.get("passage_decision"),
            payload.get("entry_shadow_confirmation"),
            payload.get("confirmed_inside_labels"),
        )
        self._update_stage(payload)
        if payload["status"] == "completed" and payload["source_kind"] == "video" and not self.frame_history:
            history_payload = self.runtime.get_frame_history(self.current_job_id, start=0, limit=5000)
            self.frame_history = history_payload["frames"]
            self.frame_slider.setEnabled(bool(self.frame_history))
            self.frame_slider.setMaximum(max(0, len(self.frame_history) - 1))
            if self.frame_history:
                self._select_frame_index(0)
        if payload["status"] in TERMINAL_JOB_STATUSES:
            self._finalize_active_job(payload)
            return

    def _update_metrics(self, metrics: dict) -> None:
        source_current = metrics.get("current_ai_input_fps", metrics.get("current_source_fps", metrics.get("source_fps")))
        source_average = metrics.get("ai_input_fps", metrics.get("source_fps"))
        unique_current = metrics.get("current_ai_input_unique_fps", metrics.get("current_unique_fps", metrics.get("unique_fps")))
        unique_average = metrics.get("ai_input_unique_fps", metrics.get("unique_fps"))
        latency_current = metrics.get("current_processing_ms", metrics.get("last_processing_ms"))
        self._record_diagnostic_sample(metrics, source_current=source_current, unique_current=unique_current, latency_current=latency_current)
        self.metric_source_fps_current.setText(format_metric_value(source_current, decimals=2))
        self.metric_source_fps_average.setText(format_metric_value(source_average, decimals=2))
        self.metric_reported_fps_current.setText(format_metric_value(metrics.get("current_reported_source_fps", metrics.get("reported_source_fps")), decimals=2))
        self.metric_reported_fps_average.setText(format_metric_value(metrics.get("reported_source_fps"), decimals=2))
        self.metric_unique_fps_current.setText(format_metric_value(unique_current, decimals=2))
        self.metric_unique_fps_average.setText(format_metric_value(unique_average, decimals=2))
        self.metric_processed_fps_current.setText(format_metric_value(metrics.get("current_processed_fps", metrics.get("processed_fps")), decimals=2))
        self.metric_processed_fps_average.setText(format_metric_value(metrics.get("processed_fps"), decimals=2))
        self.metric_latency_current.setText(format_metric_value(latency_current, decimals=1, suffix=" ms"))
        self.metric_latency_average.setText(format_metric_value(metrics.get("average_processing_ms"), decimals=1, suffix=" ms"))
        dropped = int(metrics.get("dropped_frames") or 0)
        repeated_frames = metrics.get("repeated_frames")
        repeat_ratio = metrics.get("repeat_ratio")
        max_repeat_run = metrics.get("max_repeat_run")
        dual_batch_size = metrics.get("dual_batch_size")
        dual_batch_wait_ms = metrics.get("dual_batch_wait_ms")
        dual_adaptive_batch_wait_ms = metrics.get("dual_adaptive_batch_wait_ms")
        cross_stream_faceid_batch = bool(metrics.get("cross_stream_faceid_batch"))
        cross_stream_faceid_candidates = int(metrics.get("cross_stream_faceid_candidates") or 0)
        capture_unique_fps = metrics.get("current_capture_unique_fps", metrics.get("capture_unique_fps"))
        capture_unique_value = _coerce_float(capture_unique_fps)
        ai_unique_value = _coerce_float(unique_current)
        frame_health_parts: list[str] = []
        if repeat_ratio is not None or repeated_frames is not None or dropped:
            if repeat_ratio is None:
                frame_health_parts.append(f"dup {repeated_frames or 0}")
            else:
                frame_health_parts.append(f"dup {repeat_ratio * 100:.1f}%")
            if max_repeat_run:
                frame_health_parts.append(f"run {max_repeat_run}")
            if dropped:
                frame_health_parts.append(f"drop {dropped}")
        intake_parts: list[str] = []
        if capture_unique_value is not None and ai_unique_value is not None and capture_unique_value > 0:
            input_ratio = max(0.0, min(999.0, (ai_unique_value / capture_unique_value) * 100.0))
            drop_ratio = max(0.0, 100.0 - input_ratio)
            intake_parts.extend((f"intake {input_ratio:.0f}%", f"skip {drop_ratio:.0f}%"))
        intake_summary = " | ".join(intake_parts + frame_health_parts) if (intake_parts or frame_health_parts) else "intake 100%"

        total_ai_input_fps = None
        if metrics.get("diagnostic_scope") == "all" and ai_unique_value is not None:
            total_ai_input_fps = ai_unique_value
        elif dual_batch_size is not None and ai_unique_value is not None:
            total_ai_input_fps = ai_unique_value * max(1, int(dual_batch_size))
        throughput_parts = [
            "ai --" if total_ai_input_fps is None else f"ai {total_ai_input_fps:.1f}",
        ]
        if capture_unique_value is not None:
            throughput_parts.append(f"cam {capture_unique_value:.1f}")

        # Explicit YOLO detector frame batching label
        if dual_batch_size is not None:
            batch_num = int(dual_batch_size)
            yolo_label = f"YOLO Batch: {batch_num}x ({'paired' if batch_num >= 2 else 'single'})"
            cap_str = f"cap {float(dual_batch_wait_ms):.0f}ms" if dual_batch_wait_ms is not None else "cap --"
            wait_str = f"wait {float(dual_adaptive_batch_wait_ms):.0f}ms" if dual_adaptive_batch_wait_ms is not None else "wait --"
            yolo_summary = f"{yolo_label} | {cap_str} | {wait_str}"
        else:
            yolo_summary = "YOLO Batch: 1x (single) | cap -- | wait --"
            
        # Explicit Face ID embedding batching label
        if cross_stream_faceid_batch:
            faceid_summary = f"Face ID Batch: Active ({cross_stream_faceid_candidates} candidate{'s' if cross_stream_faceid_candidates != 1 else ''})"
        else:
            faceid_summary = "Face ID Batch: 1x (single)"
            
        pacing_lines = [
            intake_summary,
            yolo_summary,
            faceid_summary + " | " + " | ".join(throughput_parts),
        ]
        self.metric_pacing.setText("\n".join(pacing_lines))
        face_detect_runs = int(metrics.get("face_detect_runs") or 0)
        quality_runs = int(metrics.get("quality_runs") or 0)
        quality_skips = int(metrics.get("quality_skips") or 0)
        antispoof_runs = int(metrics.get("antispoof_runs") or 0)
        embed_runs = int(metrics.get("embed_runs") or 0)
        match_runs = int(metrics.get("match_runs") or 0)
        skipped_tracks = int(metrics.get("locked_skip_tracks") or 0)
        cadence_skips = int(metrics.get("cadence_skip_tracks") or 0)
        max_check_skips = int(metrics.get("max_face_checks_skip_tracks") or 0)
        face_detect_region_runs = int(metrics.get("face_detect_region_runs") or 0)
        skip_count = skipped_tracks + cadence_skips + max_check_skips
        gate_lines = [
            f"Detect {face_detect_runs} | Quality {quality_runs} | PAD {antispoof_runs} | SCRFD {face_detect_region_runs}",
            f"Embed {embed_runs} | Match {match_runs} | Quality Skip {quality_skips} | Total Skip {skip_count}",
        ]
        self.metric_face_gate.setText("\n".join(gate_lines))
        if metrics.get("diagnostic_scope") == "all":
            visible_faces = int(metrics.get("visible_faces") or 0)
            visible_tracks = int(metrics.get("visible_tracks") or 0)
            self.metric_track_count.setText(
                f"{visible_faces} face / {visible_tracks} track" + ("" if visible_tracks == 1 else "s")
            )
        detect_ms = metrics.get("current_detect_ms", metrics.get("detect_ms"))
        denoise_ms = metrics.get("current_camera_denoise_ms", metrics.get("camera_denoise_ms"))
        face_ms = metrics.get("current_face_ms", metrics.get("face_ms"))
        render_ms = metrics.get("current_render_ms", metrics.get("render_ms"))
        other_ms = metrics.get("current_other_ms", metrics.get("other_ms"))
        average_detect_ms = metrics.get("average_detect_ms")
        average_denoise_ms = metrics.get("average_camera_denoise_ms")
        average_face_ms = metrics.get("average_face_ms")
        average_render_ms = metrics.get("average_render_ms")
        average_other_ms = metrics.get("average_other_ms")
        self.metric_worksplit_current_labels["Detect"].setText(format_metric_value(detect_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_current_labels["Denoise"].setText(format_metric_value(denoise_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_current_labels["Face"].setText(format_metric_value(face_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_current_labels["Post"].setText(format_metric_value(render_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_current_labels["Other"].setText(format_metric_value(other_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_average_labels["Detect"].setText(format_metric_value(average_detect_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_average_labels["Denoise"].setText(format_metric_value(average_denoise_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_average_labels["Face"].setText(format_metric_value(average_face_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_average_labels["Post"].setText(format_metric_value(average_render_ms, decimals=1, suffix=" ms"))
        self.metric_worksplit_average_labels["Other"].setText(format_metric_value(average_other_ms, decimals=1, suffix=" ms"))
        width = metrics.get("source_width")
        height = metrics.get("source_height")
        backend = metrics.get("source_backend")
        fourcc = metrics.get("source_fourcc")
        requested_width = metrics.get("requested_width")
        requested_height = metrics.get("requested_height")
        requested_fps = metrics.get("requested_fps")
        if not width or not height:
            self.metric_resolution.setText("--")
        else:
            parts = [f"{width}x{height}"]
            if backend:
                parts.append(str(backend))
            if fourcc:
                parts.append(str(fourcc))
            if requested_width and requested_height:
                requested = f"req {requested_width}x{requested_height}"
                if requested_fps is not None:
                    requested += f"@{requested_fps:g}"
                parts.append(requested)
            self.metric_resolution.setText(" | ".join(parts))
        self._update_diagnostic_trend()

    def _record_diagnostic_sample(self, metrics: dict, *, source_current: Any, unique_current: Any, latency_current: Any) -> None:
        if metrics.get("diagnostic_scope") == "all":
            key = "camera:all"
        else:
            key = self.current_job_id or ("preview:" + self.focused_stream_slot if self.preview_active else "idle")
        if key != self.diagnostic_history_key:
            self.diagnostic_history_key = key
            self.diagnostic_history.clear()
        sample = {
            "input_fps": _coerce_float(source_current),
            "fresh_fps": _coerce_float(unique_current),
            "latency_ms": _coerce_float(latency_current),
            "detect_ms": _coerce_float(metrics.get("current_detect_ms", metrics.get("detect_ms"))),
            "face_ms": _coerce_float(metrics.get("current_face_ms", metrics.get("face_ms"))),
        }
        compact_sample = {key: value for key, value in sample.items() if value is not None}
        if not compact_sample:
            return
        now = time.monotonic()
        self.diagnostic_history.append((now, compact_sample))
        cutoff = now - DIAGNOSTIC_HISTORY_SECONDS
        while self.diagnostic_history and self.diagnostic_history[0][0] < cutoff:
            self.diagnostic_history.popleft()

    def _history_values(self, metric_name: str) -> list[float]:
        return [sample[metric_name] for _timestamp, sample in self.diagnostic_history if metric_name in sample]

    def _update_diagnostic_trend(self) -> None:
        fresh_values = self._history_values("fresh_fps")
        latency_values = self._history_values("latency_ms")
        detect_values = self._history_values("detect_ms")
        face_values = self._history_values("face_ms")
        trend_parts = [
            f"fresh {format_metric_trend(fresh_values, decimals=1)}",
        ]
        if latency_values:
            trend_parts.append(f"lat {format_metric_trend(latency_values, decimals=1, suffix='ms')}")
        if detect_values or face_values:
            trend_parts.append(
                f"det {format_metric_trend(detect_values, decimals=1, suffix='ms')}"
            )
        if face_values:
            trend_parts.append(f"face {format_metric_trend(face_values, decimals=1, suffix='ms')}")
        self.metric_trend.setText("\n".join(trend_parts))

    def _flush_ui_fps(self) -> None:
        self.ui_refresh_frames = 0

    def _refresh_hosted_enrollment_status(self) -> None:
        if self.hosted_enrollment_puller is None:
            if not self.external_engine_mode:
                self.status_message.setText("READY")
            return
        if self.external_engine_mode:
            return
        self.status_message.setText(self.hosted_enrollment_puller.status_text())

    def _refresh_system_resources(self) -> None:
        resources = self.runtime.system_resources()
        available = resources.get("memory_available_bytes")
        total = resources.get("memory_total_bytes")
        rss = resources.get("process_rss_bytes")
        pressure = str(resources.get("memory_pressure") or "unknown")
        if not isinstance(available, int) or not isinstance(total, int) or total <= 0:
            self.metric_memory.setText("unavailable")
            return
        parts = [f"{available / (1024 ** 3):.1f}/{total / (1024 ** 3):.1f} GiB free"]
        if isinstance(rss, int):
            parts.append(f"app {rss / (1024 ** 3):.1f} GiB")
        if pressure != "normal":
            parts.append(pressure.upper())
        self.metric_memory.setText(" | ".join(parts))

    def closeEvent(self, event) -> None:  # pragma: no cover - UI surface
        if hasattr(self, "camera_controls_timer") and self.camera_controls_timer.isActive():
            self.camera_controls_timer.stop()
        if hasattr(self, "system_resources_timer") and self.system_resources_timer.isActive():
            self.system_resources_timer.stop()
        if hasattr(self, "refresh_timer") and self.refresh_timer.isActive():
            self.refresh_timer.stop()
        if hasattr(self, "ui_timer") and self.ui_timer.isActive():
            self.ui_timer.stop()
        if hasattr(self, "stage_timer") and self.stage_timer.isActive():
            self.stage_timer.stop()
        if self._fullscreen_stage_window is not None:
            self._fullscreen_stage_window.close()
        self._stop_camera_preview()
        if self.hosted_enrollment_puller is not None:
            self.hosted_enrollment_puller.stop()
        shutdown = getattr(self.runtime, "shutdown", None)
        if callable(shutdown):
            shutdown()
        return super().closeEvent(event)

    def _update_tracks(self, tracks: list[dict]) -> None:
        self.tracks = tracks
        visible_faces = sum(1 for track in tracks if track.get("face_bbox"))
        self.metric_track_count.setText(f"{visible_faces} face / {len(tracks)} track" + ("" if len(tracks) == 1 else "s"))
        self.track_table.setRowCount(len(tracks))
        selected_track_id = self.enrollment_track.currentData()
        self.enrollment_track.clear()
        for row, track in enumerate(tracks):
            _set_table_item(self.track_table, row, 0, track["track_id"])
            _set_table_item(self.track_table, row, 1, track["label"])
            _set_table_item(self.track_table, row, 2, track["decision_status"])
            score_value = track["candidate_score"] if track["candidate_score"] is not None else track["decision_score"]
            _set_table_item(self.track_table, row, 3, f"{score_value:.2f}" if score_value is not None else None)
            _set_table_item(self.track_table, row, 4, f"{track['sample_state']} {track['face_hits']}/{track['face_checks']}")
            reason_text = track["face_rejection_reason"] or track["decision_reason"] or ""
            reason_item = QTableWidgetItem(reason_text)
            reason_item.setToolTip(reason_text)
            self.track_table.setItem(row, 5, reason_item)
            self.enrollment_track.addItem(f"Track {track['track_id']} | {track['label']}", track["track_id"])
        if selected_track_id is not None:
            selected_index = self.enrollment_track.findData(selected_track_id)
            if selected_index >= 0:
                self.enrollment_track.setCurrentIndex(selected_index)
        elif self.enrollment_track.count() > 0:
            self.enrollment_track.setCurrentIndex(0)
        self._sync_selected_track()

    def _sync_selected_track(self) -> None:
        selected_items = self.track_table.selectedItems()
        if not selected_items:
            self._sync_selected_enrollment_track()
            return
        row = selected_items[0].row()
        if 0 <= row < len(self.tracks):
            track = self.tracks[row]
            index = self.enrollment_track.findData(track["track_id"])
            if index >= 0:
                self.enrollment_track.setCurrentIndex(index)
            self._apply_track_to_enrollment_panel(track)

    def _sync_selected_enrollment_track(self) -> None:
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            return
        track = next((item for item in self.tracks if item["track_id"] == track_id), None)
        if track is None:
            return
        self._apply_track_to_enrollment_panel(track)

    def _apply_track_to_enrollment_panel(self, track: dict) -> None:
        # Only pre-fill when the field is empty so a user-typed name is never clobbered.
        if not self.enrollment_label.text().strip():
            suggested = track["decision_label"] or track["label"]
            self.enrollment_label.setPlaceholderText(suggested)
        self.session_summary.setText(
            format_enrollment_session_summary(track.get("enrollment_session"), track["decision_reason"])
        )

    def _doorway_event_key(self, event: dict, *, reconciled: bool) -> tuple[object, ...]:
        scope = self.current_job_id or "no-job"
        if reconciled:
            return (
                scope,
                "reconciled",
                str(event.get("event_id") or ""),
                str(event.get("status") or ""),
                int(event.get("last_update_frame_index") or -1),
                round(float(event.get("confidence") or 0.0), 3),
            )
        return (
            scope,
            "raw",
            int(event.get("track_id") or -1),
            int(event.get("frame_index") or -1),
            str(event.get("direction") or ""),
        )

    def _clear_displayed_doorway_events(self) -> None:
        self._dismissed_doorway_event_keys.update(
            self._doorway_event_key(event, reconciled=False)
            for event in self._current_doorway_events
        )
        if self._current_passage_decision is not None:
            self._dismissed_passage_decision_keys.add(
                (
                    int(self._current_passage_decision.get("track_id") or -1),
                    int(self._current_passage_decision.get("frame_index") or -1),
                )
            )
        if self._current_entry_shadow_confirmation is not None:
            self._dismissed_passage_decision_keys.add(
                (
                    int(self._current_entry_shadow_confirmation.get("track_id") or -1),
                    int(self._current_entry_shadow_confirmation.get("frame_index") or -1),
                )
            )
        self._dismissed_doorway_event_keys.update(
            self._doorway_event_key(event, reconciled=True)
            for event in self._current_reconciled_entry_events
        )
        self._update_events(
            self._current_doorway_events,
            self._current_reconciled_entry_events,
            self._current_passage_decision,
            self._current_entry_shadow_confirmation,
            self._current_confirmed_inside_labels,
        )
        self.status_message.setText("Doorway event display cleared")

    def _update_events(
        self,
        events: list[dict],
        reconciled_entry_events: list[dict] | None = None,
        passage_decision: dict | None = None,
        entry_shadow_confirmation: dict | None = None,
        confirmed_inside_labels: list[str] | None = None,
    ) -> None:
        self._current_doorway_events = list(events)
        self._current_reconciled_entry_events = list(reconciled_entry_events or [])
        self._current_passage_decision = None if passage_decision is None else dict(passage_decision)
        self._current_entry_shadow_confirmation = (
            None if entry_shadow_confirmation is None else dict(entry_shadow_confirmation)
        )
        if confirmed_inside_labels is not None:
            self._current_confirmed_inside_labels = list(confirmed_inside_labels)
        visible_events = [
            event
            for event in self._current_doorway_events
            if self._doorway_event_key(event, reconciled=False) not in self._dismissed_doorway_event_keys
        ]
        visible_reconciled = [
            event
            for event in self._current_reconciled_entry_events
            if self._doorway_event_key(event, reconciled=True) not in self._dismissed_doorway_event_keys
        ]
        self.event_list.clear()
        counts: dict[tuple[str, str], int] = {}
        single_live_camera = len(self.active_camera_job_ids) == 1
        if visible_reconciled:
            for event in visible_reconciled:
                status = str(event.get("status") or "pending").lower()
                label = str(event.get("label") or "Unknown")
                confidence = max(0.0, min(1.0, float(event.get("confidence") or 0.0)))
                self.event_list.addItem(
                    f"{status.replace('_', ' ')} entry | {label} | confidence {confidence:.0%} | "
                    f"frame {int(event.get('last_update_frame_index') or event.get('first_seen_frame_index') or -1)}"
                )
        else:
            for event in visible_events:
                direction = str(event.get("direction") or "")
                label = str(event.get("label") or "Unknown")
                key = (direction, label)
                counts[key] = counts.get(key, 0) + 1
                action = "possible entry" if direction == "entry" and single_live_camera else (
                    "entered" if direction == "entry" else "left"
                )
                confidence = _coerce_float(event.get("confidence"))
                confidence_text = "" if confidence is None else f" | confidence {confidence:.0%}"
                self.event_list.addItem(
                    f"{action} | {label} | count {counts[key]}{confidence_text} | frame {event['frame_index']}"
                )
        decision_key = None if self._current_passage_decision is None else (
            int(self._current_passage_decision.get("track_id") or -1),
            int(self._current_passage_decision.get("frame_index") or -1),
        )
        if (
            not visible_events
            and not visible_reconciled
            and self._current_passage_decision
            and decision_key not in self._dismissed_passage_decision_keys
        ):
            decision = self._current_passage_decision
            if decision.get("direction") is None:
                self.event_list.addItem(
                    f"not entry | {decision.get('reason') or 'insufficient passage evidence'} | "
                    f"confidence {float(decision.get('confidence') or 0.0):.0%} | "
                    f"frame {int(decision.get('frame_index') or -1)}"
                )

        shadow_key = None if self._current_entry_shadow_confirmation is None else (
            int(self._current_entry_shadow_confirmation.get("track_id") or -1),
            int(self._current_entry_shadow_confirmation.get("frame_index") or -1),
        )
        if (
            not visible_events
            and not visible_reconciled
            and not self._current_passage_decision
            and self._current_entry_shadow_confirmation
            and shadow_key not in self._dismissed_passage_decision_keys
        ):
            shadow = self._current_entry_shadow_confirmation
            if not shadow.get("confirmed"):
                prob = float(shadow.get("probability") or 0.0)
                reason = str(shadow.get("reason") or "unconfirmed inside evidence")
                frame_idx = int(shadow.get("frame_index") or -1)
                self.event_list.addItem(
                    f"inside confirmation inconclusive | {reason} | probability {prob:.0%} | frame {frame_idx}"
                )

        inside_names: list[str] = []
        seen_names: set[str] = set()
        if confirmed_inside_labels is not None:
            for value in self._current_confirmed_inside_labels:
                label = str(value or "").strip()
                normalized_label = label.lower()
                if label and not normalized_label.startswith(("unknown", "guest")) and label not in seen_names:
                    seen_names.add(label)
                    inside_names.append(label)
        elif visible_reconciled:
            for event in visible_reconciled:
                status = str(event.get("status") or "pending").lower()
                label = str(event.get("label") or "").strip()
                identity_key = str(event.get("identity_key") or "").strip()
                if status == "confirmed" and label and label.lower() != "unknown" and not label.lower().startswith("guest") and not identity_key.startswith("guest:"):
                    if label not in seen_names:
                        seen_names.add(label)
                        inside_names.append(label)
        elif visible_events:
            for event in visible_events:
                direction = str(event.get("direction") or "")
                label = str(event.get("label") or "").strip()
                if direction == "entry" and label and label.lower() != "unknown" and not label.lower().startswith("guest"):
                    if label not in seen_names:
                        seen_names.add(label)
                        inside_names.append(label)

        if hasattr(self, "inside_occupancy_summary"):
            if inside_names:
                self.inside_occupancy_summary.setText(f"Confirmed inside: {', '.join(inside_names)}")
            else:
                self.inside_occupancy_summary.setText("Confirmed inside: None")

        overlay_groups: dict[tuple[str, str], dict[str, float | int | None]] = {}
        for event in visible_reconciled:
            status = str(event.get("status") or "pending").lower()
            if status not in {"pending", "provisional", "confirmed"}:
                continue
            action = "ENTERED" if status == "confirmed" else "POSSIBLE ENTRY"
            label = str(event.get("label") or "Unknown")
            key = (action, label)
            group = overlay_groups.setdefault(key, {"count": 0, "confidence": None})
            group["count"] = int(group["count"] or 0) + 1
            confidence = _coerce_float(event.get("confidence"))
            if confidence is not None:
                group["confidence"] = max(float(group["confidence"] or 0.0), confidence)

        if not self._current_reconciled_entry_events:
            for event in visible_events:
                if str(event.get("direction") or "") != "entry":
                    continue
                action = "POSSIBLE ENTRY" if single_live_camera else "ENTERED"
                label = str(event.get("label") or "Unknown")
                key = (action, label)
                group = overlay_groups.setdefault(key, {"count": 0, "confidence": None})
                group["count"] = int(group["count"] or 0) + 1
                confidence = _coerce_float(event.get("confidence"))
                if confidence is not None:
                    group["confidence"] = max(float(group["confidence"] or 0.0), confidence)

        overlay_lines = []
        sorted_groups = sorted(
            overlay_groups.items(),
            key=lambda item: (-int(item[1]["count"] or 0), item[0][1].lower()),
        )
        for (action, label), group in sorted_groups[:4]:
            confidence = group["confidence"]
            confidence_text = "" if confidence is None else f" CONF {float(confidence):.0%}"
            overlay_lines.append(f"{action} {label}{confidence_text} x{int(group['count'] or 0)}")
        for stage_label in self.stage_labels.values():
            if hasattr(stage_label, "setOverlayLines"):
                stage_label.setOverlayLines(overlay_lines)
        fullscreen_window = getattr(self, "_fullscreen_stage_window", None)
        if fullscreen_window is not None:
            for stage_label in fullscreen_window.labels.values():
                stage_label.setOverlayLines(overlay_lines)

    def _update_stage(self, payload: dict) -> None:
        if self.current_job_id is None:
            return
        if payload["source_kind"] == "camera" and payload["status"] == "running":
            return
        if payload["status"] == "completed" and payload["source_kind"] == "video" and self.frame_history:
            return
        try:
            frame_bytes = self.runtime.get_latest_frame_bytes(self.current_job_id)
        except KeyError:
            return
        self._set_stage_from_bytes(frame_bytes)

    def _set_stage_from_bytes(self, payload: bytes) -> None:
        pixmap = QPixmap()
        if not pixmap.loadFromData(payload, "JPG"):
            return
        self._set_stage_from_pixmap(pixmap, slot_id="A")

    def _set_stage_from_frame(self, frame, *, slot_id: str = "A") -> None:
        if frame is None:
            return
        frame = self._rotate_frame_for_display(frame)
        target_label = self.stage_labels.get(slot_id)
        if target_label is not None:
            image_height, image_width = frame.shape[:2]
            render_targets = [target_label]
            fullscreen = self._fullscreen_stage_window
            if fullscreen is not None and slot_id in fullscreen.labels:
                render_targets.append(fullscreen.labels[slot_id])
            scales: list[float] = []
            for render_target in render_targets:
                w, h = render_target.width(), render_target.height()
                if w <= 0 or h <= 0 or image_width <= 0 or image_height <= 0:
                    continue
                if getattr(render_target, "_scaling_mode", "fit") == "cover":
                    scales.append(max(float(w) / float(image_width), float(h) / float(image_height)))
                else:
                    scales.append(min(float(w) / float(image_width), float(h) / float(image_height)))
            scale = min(1.0, max(scales, default=1.0))
            if scale < 1.0:
                resized_width = max(1, int(round(float(image_width) * scale)))
                resized_height = max(1, int(round(float(image_height) * scale)))
                frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

        frame = np.ascontiguousarray(frame)
        height, width = frame.shape[:2]
        bytes_per_line = int(frame.strides[0])
        # Detach once from NumPy-owned memory. Both labels can then share Qt's
        # implicitly shared image storage safely after this method returns.
        image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_BGR888).copy()
        if target_label is None:
            return
        if hasattr(target_label, "setFrameImage"):
            target_label.setFrameImage(image)
        else:
            target_label.setPixmap(QPixmap.fromImage(image))
        self._update_fullscreen_stage(slot_id, image)
        self.ui_refresh_frames += 1

    def _set_stage_from_pixmap(self, pixmap: QPixmap, *, slot_id: str = "A") -> None:
        turns = self._display_rotation_quadrants % 4
        if turns:
            image = pixmap.toImage().transformed(
                QTransform().rotate(90 * turns)
            )
            pixmap = QPixmap.fromImage(image)
        transform_mode = Qt.TransformationMode.SmoothTransformation
        if self.preview_active:
            transform_mode = Qt.TransformationMode.FastTransformation
        elif (
            self.current_job_payload is not None
            and self.current_job_payload.get("source_kind") == "camera"
            and self.current_job_payload.get("status") == "running"
        ):
            transform_mode = Qt.TransformationMode.FastTransformation
        target_label = self.stage_labels.get(slot_id)
        if target_label is None:
            return
        scaled = pixmap.scaled(
            target_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            transform_mode,
        )
        target_label.setPixmap(scaled)
        self._update_fullscreen_stage(slot_id, pixmap.toImage())
        self.ui_refresh_frames += 1

    def _update_fullscreen_stage(self, slot_id: str, image: QImage) -> None:
        window = self._fullscreen_stage_window
        if window is None or slot_id not in window.labels:
            return
        window.labels[slot_id].setFrameImage(image)

    def _show_visible_feeds_fullscreen(self) -> None:
        slots = [slot_id for slot_id in ("A", "B") if slot_id in self.stage_labels]
        self._show_stage_fullscreen(slots if len(slots) == 2 else ["A", "B"])

    def _show_stage_fullscreen(self, slot_ids: list[str]) -> None:
        slots = [slot_id for slot_id in slot_ids if slot_id in self.stage_labels]
        if not slots:
            return
        if self._fullscreen_stage_window is not None:
            self._fullscreen_stage_window.close()
        window = _FullscreenStageWindow(slots, layout_mode=self._fullscreen_layout_mode)
        window.closed.connect(self._clear_fullscreen_stage_window)
        window.layout_mode_changed.connect(self._remember_fullscreen_layout_mode)
        window.rotate_requested.connect(self._rotate_all_feeds_clockwise)
        self._fullscreen_stage_window = window
        for slot_id in slots:
            source = self.stage_labels[slot_id]
            target = window.labels[slot_id]
            if hasattr(source, "frameImage") and source.frameImage() is not None:
                target.setFrameImage(source.frameImage())
            elif source.pixmap() is not None and not source.pixmap().isNull():
                target.setFrameImage(source.pixmap().toImage())
            else:
                target.setText(source.text() or f"CAMERA {slot_id}")
            if hasattr(source, "overlayLines"):
                target.setOverlayLines(source.overlayLines())
        source_screen = self.screen()
        if source_screen is not None:
            window.setGeometry(source_screen.geometry())
        window.showFullScreen()

    def _remember_fullscreen_layout_mode(self, mode: str) -> None:
        if mode in {"auto", "horizontal", "vertical"}:
            self._fullscreen_layout_mode = mode

    def _clear_fullscreen_stage_window(self) -> None:
        self._fullscreen_stage_window = None

    def _rotate_frame_for_display(self, frame: np.ndarray) -> np.ndarray:
        turns = self._display_rotation_quadrants % 4
        if turns == 0:
            return frame
        return np.ascontiguousarray(np.rot90(frame, k=-turns))

    def _rotate_all_feeds_clockwise(self) -> None:
        self._display_rotation_quadrants = (self._display_rotation_quadrants + 1) % 4
        # New frames arrive continuously during a live run. Repaint cached
        # images immediately as well so the button gives instant feedback when
        # a camera is idle or between frames.
        for label in self.stage_labels.values():
            image = label.frameImage() if hasattr(label, "frameImage") else None
            if image is not None and not image.isNull():
                label.setFrameImage(image.transformed(QTransform().rotate(90)))
        window = self._fullscreen_stage_window
        if window is not None:
            for label in window.labels.values():
                image = label.frameImage()
                if image is not None and not image.isNull():
                    label.setFrameImage(image.transformed(QTransform().rotate(90)))

    def _select_frame_index(self, index: int) -> None:
        if self.current_job_id is None or not self.frame_history:
            return
        self.current_frame_index = index
        frame = self.frame_history[index]
        self.frame_summary.setText(
            f"Frame {frame['frame_index']} | {frame['timestamp_ms']:.1f} ms | {frame['track_count']} tracks"
        )
        self._update_tracks(frame.get("tracks") or [])
        self._update_events(
            frame.get("events") or [],
            frame.get("reconciled_entry_events") or [],
            frame.get("passage_decision"),
            frame.get("entry_shadow_confirmation"),
            frame.get("confirmed_inside_labels"),
        )
        if frame["frame_index"] not in self.frame_cache:
            try:
                self.frame_cache[frame["frame_index"]] = self.runtime.get_job_frame_image_bytes(
                    self.current_job_id,
                    frame["frame_index"]
                )
            except Exception as exc:  # pragma: no cover - UI surface
                self._show_error(str(exc))
                return
        self._set_stage_from_bytes(self.frame_cache[frame["frame_index"]])

    def _start_guided_enrollment(self) -> None:
        if self.current_job_id is None:
            self._show_error("Start a run first")
            return
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            self._show_error("Select a track first")
            return
        label = self.enrollment_label.text().strip() or self.enrollment_label.placeholderText().strip()
        if not label:
            self._show_error("Enter a label for enrollment")
            return
        try:
            payload = self.runtime.start_track_enrollment_session(self.current_job_id, int(track_id), label)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.session_summary.setText(
            format_enrollment_session_summary(payload["session"], "Enrollment started")
        )

    def _cancel_guided_enrollment(self) -> None:
        if self.current_job_id is None:
            return
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            return
        try:
            payload = self.runtime.cancel_track_enrollment_session(self.current_job_id, int(track_id))
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.session_summary.setText(
            format_enrollment_session_summary(payload["session"], "Enrollment canceled")
        )

    def _commit_guided_enrollment(self) -> None:
        if self.current_job_id is None:
            return
        track_id = self.enrollment_track.currentData()
        if track_id is None:
            return
        try:
            payload = self.runtime.commit_track_enrollment_session(self.current_job_id, int(track_id))
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.session_summary.setText(f"Saved {payload['saved_embeddings']} embeddings for {payload['registered_label']}")
        self._refresh_active_enrollment()

    def _import_enrollment_json(self) -> None:
        backend_id = self._selected_backend_id()
        if backend_id is None:
            self._show_error("Choose a preset first")
            return
        path = _choose_file(self, caption="Import enrollment JSON", filter_text="JSON Files (*.json)")
        if path is None:
            return
        try:
            self.runtime.import_enrollment_file(path, fallback_backend=backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _export_enrollment_json(self) -> None:
        backend_id = self._selected_backend_id()
        if backend_id is None:
            self._show_error("Choose a preset first")
            return
        path = _choose_save_file(
            self,
            caption="Export enrollment JSON",
            filter_text="JSON Files (*.json)",
            default_name=f"{backend_id}.json"
        )
        if path is None:
            return
        try:
            self.runtime.export_enrollment_store(backend_id, path)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._show_info(f"Exported enrollment store to {path}")

    def _clear_enrollment_store(self) -> None:
        backend_id = self._selected_backend_id()
        if backend_id is None:
            return
        try:
            if self.hosted_enrollment_puller is not None and self.hosted_enrollment_puller.worker_token:
                self.hosted_enrollment_puller.clear_backend(backend_id)
            else:
                self.runtime.clear_active_enrollment(backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _sync_identity_selection(self) -> None:
        selected_items = self.identity_table.selectedItems()
        if not selected_items:
            return
        row = selected_items[0].row()
        if row < 0 or row >= len(self.identity_profiles):
            return
        identity = self.identity_profiles[row]
        self.identity_name.setText(str(identity["label"]))
        self._show_identity_rating(identity)

    def _show_identity_rating(self, identity: dict) -> None:
        rating = identity.get("rating") or {}
        lines = [
            f"{identity['kind']} | {identity['label']} | {identity['embedding_count']} embeddings",
            f"score {rating.get('score_10')} / 10 | {rating.get('status')}",
            f"cohesion {rating.get('cohesion')} | coverage {rating.get('coverage')} | separation {rating.get('separation_score')}",
        ]
        if identity.get("kind") == "enrollment" and identity.get("template_embedding_count"):
            lines.insert(
                1,
                f"{identity.get('captured_embedding_count', 0)} captured + "
                f"{identity.get('template_embedding_count', 0)} matching template",
            )
        if rating.get("nearest_other_label") is not None:
            lines.append(f"nearest {rating.get('nearest_other_label')} sim {rating.get('nearest_other_similarity')}")
        possible_matches = identity.get("possible_matches") or []
        if possible_matches:
            best = possible_matches[0]
            lines.append(
                "possible identity: "
                f"{best.get('label')} | {best.get('status')} | evidence {best.get('evidence_score')} "
                f"| best {best.get('best_similarity')} | centroid {best.get('centroid_similarity')}"
            )
            match_needs = best.get("needs") or []
            if match_needs:
                lines.append("merge needs: " + ", ".join(match_needs))
        needs = rating.get("needs") or []
        if needs:
            lines.append("needs: " + ", ".join(needs))
        duplicate_groups = rating.get("duplicate_groups") or []
        if duplicate_groups:
            lines.append(f"duplicates: {duplicate_groups}")
        outliers = rating.get("outlier_indices") or []
        if outliers:
            lines.append(f"outliers: {outliers}")
        lines.append(f"best: {rating.get('best_indices')}")
        lines.append(f"curated: {rating.get('curated_indices')}")
        self.identity_rating_details.setPlainText("\n".join(lines))

    def _rename_identity(self) -> None:
        backend_id = self._selected_backend_id()
        selected_items = self.identity_table.selectedItems()
        if backend_id is None or not selected_items:
            return
        row = selected_items[0].row()
        if row < 0 or row >= len(self.identity_profiles):
            return
        identity = self.identity_profiles[row]
        new_label = self.identity_name.text().strip()
        if not new_label:
            return
        try:
            if identity["kind"] == "guest":
                self.runtime.rename_guest_profile(identity["id"], new_label)
            elif self.hosted_enrollment_puller is not None:
                if not self.hosted_enrollment_puller.worker_token:
                    self._show_error(
                        "Rename requires MODEL_WORKER_TOKEN in .env.local — "
                        "without it the rename would only apply locally and never sync to other devices."
                    )
                    return
                self.hosted_enrollment_puller.rename_identity(backend_id, identity["label"], new_label)
            else:
                self.runtime.rename_active_enrollment(identity["label"], new_label, backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _delete_identity(self) -> None:
        backend_id = self._selected_backend_id()
        selected_items = self.identity_table.selectedItems()
        if backend_id is None or not selected_items:
            return
        row = selected_items[0].row()
        if row < 0 or row >= len(self.identity_profiles):
            return
        identity = self.identity_profiles[row]
        try:
            if identity["kind"] == "guest":
                self.runtime.delete_guest_profile(identity["id"])
            elif self.hosted_enrollment_puller is not None:
                if not self.hosted_enrollment_puller.worker_token:
                    self._show_error(
                        "Delete requires MODEL_WORKER_TOKEN in .env.local — "
                        "without it the delete would only apply locally and never sync to other devices."
                    )
                    return
                self.hosted_enrollment_puller.delete_identity(backend_id, identity["label"])
            else:
                self.runtime.delete_active_enrollment(identity["label"], backend_id)
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_active_enrollment()

    def _create_benchmark_event(self) -> None:
        title = self.event_title.text().strip()
        if not title:
            self._show_error("Benchmark event title cannot be empty")
            return
        notes = self.event_notes.toPlainText().strip()
        self.runtime.create_benchmark_event(title, notes)
        self.event_title.clear()
        self.event_notes.clear()
        self._refresh_benchmarks()

    def _selected_event_ids(self) -> list[str]:
        return [
            item.data(Qt.ItemDataRole.UserRole)["id"]
            for item in self.benchmark_event_list.selectedItems()
        ]

    def _add_benchmark_view(self) -> None:
        event_ids = self._selected_event_ids()
        if len(event_ids) != 1:
            self._show_error("Select exactly one event to add a view")
            return
        path = _choose_file(self, caption="Choose benchmark view clip", filter_text="Video Files (*.mp4 *.mov *.avi *.mkv)")
        if path is None:
            return
        label = self.view_label.text().strip() or Path(path).stem
        try:
            self.runtime.add_benchmark_view(
                event_id=event_ids[0],
                source_path=path,
                original_name=Path(path).name,
                label=label,
                camera_role=self.view_camera_role.currentText(),
                expected_direction=self.view_direction.currentText(),
            )
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_benchmarks()

    def _selected_suite_preset_ids(self) -> list[str]:
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.suite_preset_list.selectedItems()]

    def _selected_stress_preset_ids(self) -> list[str]:
        selected: list[str] = []
        for index in range(self.stress_preset_list.count()):
            item = self.stress_preset_list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.data(Qt.ItemDataRole.UserRole))
        return selected

    def _create_benchmark_suite(self) -> None:
        event_ids = self._selected_event_ids()
        preset_ids = self._selected_suite_preset_ids()
        if not event_ids:
            self._show_error("Select at least one benchmark event")
            return
        if not preset_ids:
            self._show_error("Select at least one preset for the suite")
            return
        name = self.suite_name.text().strip() or "SmartCampus suite"
        try:
            self.runtime.create_benchmark_suite(
                name=name,
                event_ids=event_ids,
                preset_ids=preset_ids,
                stress_preset_ids=self._selected_stress_preset_ids(),
            )
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self.suite_name.clear()
        self._refresh_benchmarks()

    def _on_suite_selected(self) -> None:
        item = self.suite_list.currentItem()
        if item is None:
            return
        suite = item.data(Qt.ItemDataRole.UserRole)
        self.case_table.setRowCount(len(suite["cases"]))
        for row, case in enumerate(suite["cases"]):
            analysis = case.get("result", {}).get("analysis", {})
            tracks = analysis.get("tracks", [])
            known_count = sum(1 for track in tracks if track.get("final_is_known"))
            _set_table_item(self.case_table, row, 0, case["id"])
            _set_table_item(self.case_table, row, 1, case["preset_label"])
            _set_table_item(self.case_table, row, 2, case["view"]["label"])
            _set_table_item(self.case_table, row, 3, case["status"])
            _set_table_item(self.case_table, row, 4, case.get("result", {}).get("event_count"))
            _set_table_item(self.case_table, row, 5, known_count)
            self.case_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, case)

    def _on_case_selected(self) -> None:
        selected_items = self.case_table.selectedItems()
        if not selected_items:
            return
        case = self.case_table.item(selected_items[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        if case is None:
            return
        self.last_selected_case_id = case["id"]
        review = case.get("review", {})
        self.review_identity.setCurrentIndex(_bool_to_index(review.get("identity_correct")))
        self.review_direction.setCurrentIndex(_bool_to_index(review.get("direction_correct")))
        self.review_usable.setCurrentIndex(_bool_to_index(review.get("usable_for_prod")))
        self.review_notes.setPlainText(review.get("notes", ""))

    def _save_case_review(self) -> None:
        if self.last_selected_case_id is None:
            self._show_error("Select a benchmark case first")
            return
        try:
            self.runtime.update_benchmark_case_review(
                case_id=self.last_selected_case_id,
                identity_correct=_index_to_bool(self.review_identity.currentIndex()),
                direction_correct=_index_to_bool(self.review_direction.currentIndex()),
                usable_for_prod=_index_to_bool(self.review_usable.currentIndex()),
                notes=self.review_notes.toPlainText(),
            )
        except Exception as exc:  # pragma: no cover - UI surface
            self._show_error(str(exc))
            return
        self._refresh_benchmarks()


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Run the SmartCampus desktop app.")
    parser.add_argument(
        "--config",
        type=Path,
        help=(
            "Config JSON path. Defaults to SMARTCAMPUS_CONFIG, then the local "
            "Jetson runtime config on Jetson, otherwise config.json."
        ),
    )
    parser.add_argument(
        "--terminal",
        action="store_true",
        help="Auto-start the default physical cameras and open the touch fullscreen view.",
    )
    parser.add_argument(
        "--external-engine",
        action="store_true",
        help="Attach to the standalone engine IPC without opening cameras or loading GPU providers.",
    )
    parser.add_argument(
        "--ipc-dir",
        type=Path,
        default=default_ipc_dir(),
        help="Shared preview/status directory used by the standalone engine.",
    )
    return parser.parse_known_args(argv)


def _looks_like_jetson() -> bool:
    machine = platform.machine().lower()
    if machine not in {"aarch64", "arm64"}:
        return False
    return Path("/etc/nv_tegra_release").exists() or Path("/proc/device-tree/model").exists()


def resolve_desktop_config_path(explicit_config: Path | None = None) -> Path:
    if explicit_config is not None:
        return explicit_config

    env_config = os.environ.get(SMARTCAMPUS_CONFIG_ENV, "").strip()
    if env_config:
        return Path(env_config)

    if _looks_like_jetson() and JETSON_RUNTIME_CONFIG.exists():
        return JETSON_RUNTIME_CONFIG

    return ROOT_DIR / "config.json"


def main() -> None:  # pragma: no cover - exercised manually when desktop deps are installed
    if QApplication is None:
        raise RuntimeError("PySide6 is not installed. Run: pip install -e .[desktop]")
    args, qt_args = parse_args(sys.argv[1:])
    if args.terminal and args.external_engine:
        raise SystemExit("--terminal and --external-engine are mutually exclusive")
    configure_application_logging()
    if _looks_like_jetson():
        # This also captures ONNX Runtime's harmless missing-DRM-vendor probe
        # warning before any optional desktop path imports ORT indirectly.
        preload_onnxruntime()
    performance_lease = None if args.external_engine else JetsonPerformanceLease()
    if performance_lease is not None:
        performance_lease.acquire()
    try:
        app = QApplication([sys.argv[0], *qt_args])
        app.setApplicationName("SmartCampus Desktop")
        if performance_lease is not None:
            app.aboutToQuit.connect(performance_lease.release)
        runtime = SmartCampusRuntime(
            config_path=resolve_desktop_config_path(args.config),
            performance_activity_callback=(
                None if performance_lease is None else performance_lease.notify_person_activity
            ),
        )
        hosted_enrollment_puller = hosted_enrollment_puller_from_env(
            runtime,
            limit=1 if args.terminal else 3,
        )
        if hosted_enrollment_puller is not None and not args.terminal and not args.external_engine:
            hosted_enrollment_puller.start()
        window = DesktopWindow(
            runtime,
            hosted_enrollment_puller=hosted_enrollment_puller,
            terminal_mode=args.terminal,
            external_engine_mode=args.external_engine,
            ipc_dir=args.ipc_dir,
        )
        window.show()

        def _request_graceful_shutdown(signum, _frame) -> None:
            logger.info("Received signal %s; closing the desktop cleanly", signum)
            QTimer.singleShot(0, window.close)

        signal.signal(signal.SIGTERM, _request_graceful_shutdown)
        signal.signal(signal.SIGINT, _request_graceful_shutdown)
        if hosted_enrollment_puller is not None and args.terminal:
            # Let terminal startup create the live jobs first; the puller then
            # waits until their post-YOLO shared face stack is registered.
            QTimer.singleShot(0, hosted_enrollment_puller.start)
        exit_code = app.exec()
    finally:
        if performance_lease is not None:
            performance_lease.release()
    raise SystemExit(exit_code)


if __name__ == "__main__":  # pragma: no cover - module entrypoint
    main()
