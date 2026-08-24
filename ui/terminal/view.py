from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .layout import (
    PORTRAIT_CAMERA_ORDER,
    attendance_canvas,
    attendance_signature,
    portrait_attendance_height,
    portrait_pane_height,
)


class TerminalView(QWidget):
    """Shared lightweight portrait view used by the LCD and desktop mirror."""

    def __init__(self, *, width: int, height: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.display_width = int(width)
        self.display_height = int(height)
        self.pane_height = portrait_pane_height(self.display_height, self.display_width)
        self.attendance_height = portrait_attendance_height(
            self.display_height,
            self.display_width,
        )
        self._attendance_signature: tuple[Any, ...] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.camera_labels: dict[str, QLabel] = {}
        for index, slot_id in enumerate(PORTRAIT_CAMERA_ORDER):
            label = QLabel(f"CAMERA {slot_id} WAITING")
            label.setAlignment(Qt.AlignCenter)
            label.setFixedSize(self.display_width, self.pane_height)
            label.setStyleSheet(
                "background:black;color:#dce7ee;"
                + ("border-bottom:2px solid #1e3040;" if index == 0 else "")
            )
            layout.addWidget(label)
            self.camera_labels[slot_id] = label

        self.attendance_label = QLabel()
        self.attendance_label.setAlignment(Qt.AlignCenter)
        self.attendance_label.setFixedSize(self.display_width, self.attendance_height)
        self.attendance_label.setStyleSheet("background:#0c121a;")
        layout.addWidget(self.attendance_label)
        self.setFixedSize(self.display_width, self.display_height)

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

    def set_camera_frame(self, slot_id: str, frame: np.ndarray) -> None:
        label = self.camera_labels[slot_id]
        label.setText("")
        label.setPixmap(
            self._pixmap(frame).scaled(
                self.display_width,
                self.pane_height,
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
        )

    def set_camera_message(self, message: str) -> None:
        for label in self.camera_labels.values():
            label.clear()
            label.setText(message)

    def set_status(self, status: dict[str, Any] | None) -> None:
        signature = attendance_signature(status)
        if signature == self._attendance_signature:
            return
        frame = attendance_canvas(
            self.display_width,
            self.attendance_height,
            status,
        )
        self.attendance_label.setPixmap(self._pixmap(frame))
        self._attendance_signature = signature
