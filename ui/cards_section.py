"""
Cards section: three CardWidgets for Original, Simulated Sonar, Enhanced Output.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, QSize, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QLabel,
    QSlider,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QHBoxLayout,   # ✅ FIXED: Added missing import
    QWidget,
)


def _scaled_pixmap(pixmap: QPixmap, max_size: QSize) -> QPixmap:
    if pixmap.isNull():
        return pixmap
    return pixmap.scaled(
        max_size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class _SingleImageLabel(QWidget):
    """Single image display, scaled to fit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._label = QLabel(self)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self._label, 1)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._update()

    def _update(self) -> None:
        if self._pixmap.isNull():
            self._label.clear()
            return

        scaled = _scaled_pixmap(self._pixmap, self._label.size())
        self._label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update()


class _SplitCompareView(QWidget):
    """Before/after split with slider."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._before = QPixmap()
        self._after = QPixmap()
        self._ratio = 0.5

        self._label = QLabel(self)
        self._label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setRange(0, 100)
        self._slider.setValue(50)
        self._slider.valueChanged.connect(self._on_slider)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self._label, 1)
        layout.addWidget(self._slider, 0)

    def set_pixmaps(self, before: QPixmap, after: QPixmap) -> None:
        self._before = before
        self._after = after
        self._update()

    def _on_slider(self, val: int) -> None:
        self._ratio = val / 100.0
        self._update()

    def _update(self) -> None:
        if self._before.isNull() or self._after.isNull():
            self._label.clear()
            return

        w = self._label.width()
        h = self._label.height()

        if w <= 0 or h <= 0:
            return

        size = QSize(w, h)

        b = self._before.scaled(
            size,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        a = self._after.scaled(
            size,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        sx = int(w * self._ratio)

        composite = QPixmap(w, h)
        composite.fill(QColor(234, 244, 251))

        painter = QPainter(composite)

        if sx > 0:
            painter.drawPixmap(0, 0, b, 0, 0, sx, h)

        if sx < w:
            painter.drawPixmap(sx, 0, a, sx, 0, w - sx, h)

        painter.setPen(QColor(31, 41, 51))
        painter.drawLine(sx, 0, sx, h)
        painter.end()

        self._label.setPixmap(composite)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update()


class CardWidget(QFrame):
    """Frost card with title and image area."""

    clicked = pyqtSignal()

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.setObjectName("cardFrame")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumSize(350, 300)

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setColor(QColor(0, 0, 0, 40))
        shadow.setOffset(0, 4)
        self.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        title_label = QLabel(title, self)
        title_label.setObjectName("cardTitle")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)

        self._stack = QStackedWidget(self)
        self._single = _SingleImageLabel(self)
        self._split = _SplitCompareView(self)

        self._stack.addWidget(self._single)
        self._stack.addWidget(self._split)

        layout.addWidget(self._stack, 1)

        self._stack.setCurrentWidget(self._single)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._stack.setCurrentWidget(self._single)
        self._single.set_pixmap(pixmap)

    def set_compare_mode(
        self,
        on: bool,
        before: QPixmap | None = None,
        after: QPixmap | None = None,
    ) -> None:
        if on and before is not None and after is not None:
            self._stack.setCurrentWidget(self._split)
            self._split.set_pixmaps(before, after)
        else:
            self._stack.setCurrentWidget(self._single)
            if after is not None:
                self._single.set_pixmap(after)

    def is_compare_mode(self) -> bool:
        return self._stack.currentWidget() == self._split

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        self.clicked.emit()


class CardsSection(QWidget):
    """Three card widgets in a horizontal layout."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QHBoxLayout(self)  # ✅ Now valid
        layout.setSpacing(40)
        layout.setContentsMargins(60, 40, 60, 20)

        self.original_card = CardWidget("Original", self)
        self.sonar_card = CardWidget("Simulated Sonar", self)
        self.enhanced_card = CardWidget("Enhanced Output", self)

        layout.addWidget(self.original_card, 1)
        layout.addWidget(self.sonar_card, 1)
        layout.addWidget(self.enhanced_card, 1)