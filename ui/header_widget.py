"""
Header section: title, subtitle, separator.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


class HeaderWidget(QWidget):
    """Title, subtitle, and separator line."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        title = QLabel("Multimodal Underwater Enhancement", self)
        title.setObjectName("titleLabel")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel("Transformer-Based RGB + Sonar Fusion", self)
        subtitle.setObjectName("subtitleLabel")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(subtitle)

        sep = QFrame(self)
        sep.setObjectName("separator")
        sep.setFixedHeight(1)
        sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)
