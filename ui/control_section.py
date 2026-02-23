"""
Control section: buttons row and settings row. Independent from cards.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class ControlSection(QWidget):
    """Buttons row (centered) and settings row (mode, slider, checkbox)."""

    upload_clicked = pyqtSignal()
    run_clicked = pyqtSignal()
    save_clicked = pyqtSignal()
    clear_clicked = pyqtSignal()
    model_mode_changed = pyqtSignal(str)
    intensity_changed = pyqtSignal(float)
    show_sonar_changed = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(20)
        layout.setContentsMargins(60, 20, 60, 30)

        buttons_row = QHBoxLayout()
        buttons_row.setSpacing(30)
        buttons_row.addStretch(1)

        self._upload_btn = QPushButton("Upload Image", self)
        self._upload_btn.setObjectName("primaryButton")
        self._upload_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._upload_btn.setMinimumHeight(48)
        self._upload_btn.clicked.connect(self.upload_clicked.emit)
        self._upload_btn.adjustSize()
        self._upload_btn.setMinimumWidth(self._upload_btn.sizeHint().width() + 30)
        buttons_row.addWidget(self._upload_btn)

        self._run_btn = QPushButton("Run Enhancement", self)
        self._run_btn.setObjectName("primaryButton")
        self._run_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._run_btn.setMinimumHeight(48)
        self._run_btn.clicked.connect(self.run_clicked.emit)
        self._run_btn.adjustSize()
        self._run_btn.setMinimumWidth(self._run_btn.sizeHint().width() + 30)
        buttons_row.addWidget(self._run_btn)

        self._save_btn = QPushButton("Save Output", self)
        self._save_btn.setObjectName("primaryButton")
        self._save_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._save_btn.setMinimumHeight(48)
        self._save_btn.clicked.connect(self.save_clicked.emit)
        self._save_btn.adjustSize()
        self._save_btn.setMinimumWidth(self._save_btn.sizeHint().width() + 30)
        buttons_row.addWidget(self._save_btn)

        self._clear_btn = QPushButton("Clear", self)
        self._clear_btn.setObjectName("primaryButton")
        self._clear_btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._clear_btn.setMinimumHeight(48)
        self._clear_btn.clicked.connect(self.clear_clicked.emit)
        self._clear_btn.adjustSize()
        self._clear_btn.setMinimumWidth(self._clear_btn.sizeHint().width() + 30)
        buttons_row.addWidget(self._clear_btn)

        buttons_row.addStretch(1)
        layout.addLayout(buttons_row)

        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Model Mode:", self))
        self._mode_combo = QComboBox(self)
        self._mode_combo.addItems(["Demo Mode", "RGB Only", "Concat Fusion", "Cross Attention"])
        self._mode_combo.currentTextChanged.connect(self.model_mode_changed.emit)
        settings_row.addWidget(self._mode_combo)

        settings_row.addWidget(QLabel("Enhancement Intensity:", self))
        self._intensity_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._intensity_slider.setRange(0, 100)
        self._intensity_slider.setValue(100)
        self._intensity_slider.valueChanged.connect(lambda v: self.intensity_changed.emit(v / 100.0))
        settings_row.addWidget(self._intensity_slider)

        self._sonar_check = QCheckBox("Show Sonar Overlay", self)
        self._sonar_check.setChecked(True)
        self._sonar_check.toggled.connect(self.show_sonar_changed.emit)
        settings_row.addWidget(self._sonar_check)

        settings_row.addStretch(1)

        self._progress = QProgressBar(self)
        self._progress.setMinimum(0)
        self._progress.setMaximum(0)
        self._progress.setVisible(False)
        settings_row.addWidget(self._progress)

        layout.addLayout(settings_row)

    def set_run_enabled(self, enabled: bool) -> None:
        self._run_btn.setEnabled(enabled)

    def set_save_enabled(self, enabled: bool) -> None:
        self._save_btn.setEnabled(enabled)

    def set_processing(self, processing: bool) -> None:
        self._run_btn.setEnabled(not processing)
        self._progress.setVisible(processing)

    def is_demo_mode(self) -> bool:
        return self._mode_combo.currentText() == "Demo Mode"

    def enhancement_intensity(self) -> float:
        return self._intensity_slider.value() / 100.0

    def show_sonar_overlay(self) -> bool:
        return self._sonar_check.isChecked()

    def set_mode_combo_text(self, text: str) -> None:
        self._mode_combo.setCurrentText(text)
