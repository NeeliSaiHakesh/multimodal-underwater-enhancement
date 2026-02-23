"""
Right-side info card: device, model status, inference time,
image resolution, parameter count.
"""

from __future__ import annotations

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QFrame, QGraphicsDropShadowEffect, QLabel, QVBoxLayout, QWidget


class InfoPanel(QFrame):
    """Frost card showing device, model status, inference time, resolution, params."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("infoCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(0, 0, 0, 35))
        shadow.setOffset(0, 2)
        self.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setSpacing(0)

        self._device_title = QLabel("Device", self)
        self._device_title.setObjectName("infoTitle")
        self._device_value = QLabel("—", self)
        self._device_value.setObjectName("infoValue")
        self._model_title = QLabel("Model Status", self)
        self._model_title.setObjectName("infoTitle")
        self._model_value = QLabel("—", self)
        self._model_value.setObjectName("infoValue")
        self._inference_title = QLabel("Inference Time", self)
        self._inference_title.setObjectName("infoTitle")
        self._inference_value = QLabel("—", self)
        self._inference_value.setObjectName("infoValue")
        self._resolution_title = QLabel("Image Resolution", self)
        self._resolution_title.setObjectName("infoTitle")
        self._resolution_value = QLabel("—", self)
        self._resolution_value.setObjectName("infoValue")
        self._params_title = QLabel("Parameter Count", self)
        self._params_title.setObjectName("infoTitle")
        self._params_value = QLabel("—", self)
        self._params_value.setObjectName("infoValue")

        for title, value in [
            (self._device_title, self._device_value),
            (self._model_title, self._model_value),
            (self._inference_title, self._inference_value),
            (self._resolution_title, self._resolution_value),
            (self._params_title, self._params_value),
        ]:
            layout.addWidget(title)
            layout.addWidget(value)

    def set_device(self, text: str) -> None:
        self._device_value.setText(text)

    def set_model_status(self, text: str) -> None:
        self._model_value.setText(text)

    def set_inference_time(self, text: str) -> None:
        self._inference_value.setText(text)

    def set_resolution(self, text: str) -> None:
        self._resolution_value.setText(text)

    def set_parameter_count(self, text: str) -> None:
        self._params_value.setText(text)
