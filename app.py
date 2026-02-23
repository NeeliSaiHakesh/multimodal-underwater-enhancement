"""
Desktop entry point for the Multimodal Underwater Enhancement application.

Run:
    python app.py
"""

from __future__ import annotations

import logging
import sys

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QMessageBox

from core.model_loader import detect_device, load_model
from ui.main_window import MainWindow


def _configure_logging() -> None:
    """Configure root logging for the application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    """Application entry point."""
    _configure_logging()
    logger = logging.getLogger(__name__)

    try:
        device = detect_device()
        model, status = load_model(device)

        device_str = str(device)
        model_status = "Loaded" if status.startswith("Loaded") else "Demo Mode"
        param_count = sum(p.numel() for p in model.parameters())

        print("---------------------------------------")
        print("Multimodal Underwater Enhancement")
        print(f"Device: {device_str}")
        print(f"Model Status: {model_status}")
        print("---------------------------------------")

        logger.info("Using device: %s", device_str)
        logger.info("Model load status: %s", status)

        app = QApplication(sys.argv)
        app.setFont(QFont("Helvetica", 13))
        window = MainWindow(
            model=model,
            device=device,
            model_status=status,
            parameter_count=param_count,
        )
        window.show()
        sys.exit(app.exec())
    except Exception as exc:
        logging.exception("Fatal error during application startup: %s", exc)
        try:
            app = QApplication(sys.argv)
            QMessageBox.critical(
                None,
                "Application Error",
                f"Startup failed:\n{exc}",
            )
            sys.exit(1)
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
