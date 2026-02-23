"""
Main window: layout, sections, worker thread, signal/slot connections.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import QThread, Qt, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from core import image_processing as ip
from ui.cards_section import CardsSection
from ui.control_section import ControlSection
from ui.header_widget import HeaderWidget
from ui.info_panel import InfoPanel
from ui.worker import InferenceWorker


def _pil_to_qpixmap(pil_img: Image.Image) -> QPixmap:
    arr = np.ascontiguousarray(pil_img.convert("RGB"))
    h, w = arr.shape[:2]
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def _numpy_rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    if rgb.dtype in (np.float32, np.float64):
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    else:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)

    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class MainWindow(QMainWindow):
    def __init__(self, model, device, model_status: str, parameter_count: int = 0) -> None:
        super().__init__()

        self._model = model
        self._device = device
        self._model_status = model_status
        self._parameter_count = parameter_count

        self._original_pil: Image.Image | None = None
        self._original_np: np.ndarray | None = None
        self._enhanced_pil: Image.Image | None = None
        self._sonar_np: np.ndarray | None = None
        self._original_pixmap: QPixmap | None = None
        self._enhanced_pixmap: QPixmap | None = None

        self._thread: QThread | None = None
        self._worker: InferenceWorker | None = None

        self._load_stylesheet()
        self._build_ui()
        self._connect_signals()
        self._center_and_size()
        self._update_info_panel()

    # --------------------------------------------------

    def _load_stylesheet(self) -> None:
        qss_path = Path(__file__).resolve().parent / "styles.qss"
        if qss_path.exists():
            self.setStyleSheet(qss_path.read_text())

    # --------------------------------------------------

    def _build_ui(self) -> None:
        self.setWindowTitle("Multimodal Underwater Enhancement")
        self.setMinimumSize(1400, 850)

        central_widget = QWidget()
        main_h_layout = QHBoxLayout()
        central_widget.setLayout(main_h_layout)

        central_background = QWidget()
        central_background.setObjectName("centralBackground")

        main_vertical = QVBoxLayout()
        central_background.setLayout(main_vertical)

        header = HeaderWidget(self)
        main_vertical.addWidget(header)

        self._cards_section = CardsSection(self)
        main_vertical.addWidget(self._cards_section, 1)

        self._control_section = ControlSection(self)
        main_vertical.addWidget(self._control_section)

        main_vertical.addStretch(1)

        main_h_layout.addWidget(central_background, 1)

        self._info_panel = InfoPanel(self)
        self._info_panel.setFixedWidth(300)
        main_h_layout.addWidget(self._info_panel)

        self.setCentralWidget(central_widget)

        self._info_panel.set_device(str(self._device))
        self._info_panel.set_model_status(self._model_status)
        self._info_panel.set_parameter_count(f"{self._parameter_count:,}")

        self._control_section.set_run_enabled(True)
        self._control_section.set_save_enabled(False)

        self._cards_section.enhanced_card.setCursor(Qt.CursorShape.PointingHandCursor)

    # --------------------------------------------------

    def _connect_signals(self) -> None:
        self._control_section.upload_clicked.connect(self._on_upload)
        self._control_section.run_clicked.connect(self._on_run)
        self._control_section.save_clicked.connect(self._on_save)
        self._control_section.clear_clicked.connect(self._on_clear)
        self._control_section.show_sonar_changed.connect(self._on_show_sonar_changed)

    # --------------------------------------------------

    def _center_and_size(self) -> None:
        self.resize(1400, 850)
        screen = self.screen()
        if screen:
            geo = screen.availableGeometry()
            self.move(
                geo.x() + (geo.width() - self.width()) // 2,
                geo.y() + (geo.height() - self.height()) // 2,
            )

    # --------------------------------------------------

    def _update_info_panel(self) -> None:
        if self._original_pil:
            w, h = self._original_pil.size
            self._info_panel.set_resolution(f"{w} × {h}")
        else:
            self._info_panel.set_resolution("—")

    # --------------------------------------------------

    def _on_upload(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select image", "", "Images (*.jpg *.jpeg *.png)"
        )

        if not path:
            return

        try:
            pil_img, np_img = ip.load_image(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            return

        self._original_pil = pil_img
        self._original_np = np_img
        self._original_pixmap = _pil_to_qpixmap(pil_img)

        self._cards_section.original_card.set_pixmap(self._original_pixmap)
        self._cards_section.sonar_card.set_pixmap(QPixmap())
        self._cards_section.enhanced_card.set_pixmap(QPixmap())

        self._enhanced_pil = None
        self._sonar_np = None

        self._control_section.set_run_enabled(True)
        self._control_section.set_save_enabled(False)

        self._update_info_panel()
        self._info_panel.set_inference_time("—")

    # --------------------------------------------------

    def _on_run(self) -> None:
        if self._original_pil is None:
            QMessageBox.warning(self, "No image", "Upload image first.")
            return

        self._control_section.set_processing(True)

        self._worker = InferenceWorker(
            self._original_pil,
            self._original_np,
            self._model,
            self._device,
            self._model_status,
            use_demo_mode=self._control_section.is_demo_mode(),
            enhancement_intensity=self._control_section.enhancement_intensity(),
        )

        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_inference_finished)
        self._worker.error.connect(self._on_inference_error)

        self._thread.start()

    # --------------------------------------------------

    @pyqtSlot(object, object, float)
    def _on_inference_finished(self, enhanced_pil, sonar_np, elapsed_ms):

        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None

        self._control_section.set_processing(False)

        # Save results
        self._enhanced_pil = enhanced_pil
        self._sonar_np = sonar_np

        # Enhanced image
        self._enhanced_pixmap = _pil_to_qpixmap(enhanced_pil)
        self._cards_section.enhanced_card.set_pixmap(self._enhanced_pixmap)

        # Sonar image
        sonar_uint8 = (np.clip(sonar_np, 0, 1) * 255).astype(np.uint8)
        sonar_rgb = np.stack([sonar_uint8] * 3, axis=-1)
        sonar_pixmap = _numpy_rgb_to_qpixmap(sonar_rgb)
        self._cards_section.sonar_card.set_pixmap(sonar_pixmap)

        self._control_section.set_save_enabled(True)
        self._info_panel.set_inference_time(f"{elapsed_ms:.1f} ms")

    # --------------------------------------------------

    @pyqtSlot(str)
    def _on_inference_error(self, message):

        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None

        self._control_section.set_processing(False)
        QMessageBox.critical(self, "Error", message)

    # --------------------------------------------------

    def _on_show_sonar_changed(self, checked: bool) -> None:
        if not checked:
            self._cards_section.sonar_card.set_pixmap(QPixmap())
        elif self._sonar_np is not None:
            sonar_uint8 = (np.clip(self._sonar_np, 0, 1) * 255).astype(np.uint8)
            sonar_rgb = np.stack([sonar_uint8] * 3, axis=-1)
            self._cards_section.sonar_card.set_pixmap(_numpy_rgb_to_qpixmap(sonar_rgb))

    # --------------------------------------------------

    def _on_save(self) -> None:
        if not self._enhanced_pil:
            QMessageBox.warning(self, "No output", "Run enhancement first.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save", "", "PNG (*.png)")
        if not path:
            return

        self._enhanced_pil.save(path)

    # --------------------------------------------------

    def _on_clear(self) -> None:
        self._original_pil = None
        self._original_np = None
        self._enhanced_pil = None
        self._sonar_np = None

        self._cards_section.original_card.set_pixmap(QPixmap())
        self._cards_section.sonar_card.set_pixmap(QPixmap())
        self._cards_section.enhanced_card.set_pixmap(QPixmap())

        self._control_section.set_run_enabled(False)
        self._control_section.set_save_enabled(False)

        self._update_info_panel()
        self._info_panel.set_inference_time("—")