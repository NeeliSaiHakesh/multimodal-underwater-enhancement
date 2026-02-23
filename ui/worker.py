"""
Background worker for inference. Runs on QThread and emits signals
for UI updates. Uses core.image_processing and model.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
from PyQt6.QtCore import QObject, pyqtSignal

from core import image_processing as ip

if TYPE_CHECKING:
    from PIL import Image


class InferenceWorker(QObject):
    """Runs enhancement (classical or model) in a background thread."""

    finished = pyqtSignal(object, object, float)
    error = pyqtSignal(str)

    def __init__(
        self,
        original_pil: Image.Image,
        original_np,
        model,
        device,
        model_status: str,
        use_demo_mode: bool,
        enhancement_intensity: float,
    ) -> None:
        super().__init__()
        self.original_pil = original_pil
        self.original_np = original_np
        self.model = model
        self.device = device
        self.model_status = model_status
        self.use_demo_mode = use_demo_mode
        self.enhancement_intensity = max(0.0, min(1.0, enhancement_intensity))

    def run(self) -> None:
        try:
            sonar_np = ip.generate_fake_sonar(self.original_np)

            if self.use_demo_mode:
                start = time.perf_counter()
                enhanced_np = ip.classical_enhancement(self.original_np)
                if self.enhancement_intensity < 1.0:
                    enhanced_np = (
                        (1.0 - self.enhancement_intensity) * self.original_np
                        + self.enhancement_intensity * enhanced_np
                    )
                    enhanced_np = enhanced_np.astype("float32")
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                enhanced_pil = ip.enhanced_np_to_pil(enhanced_np, self.original_pil.size)
            else:
                rgb_tensor, sonar_tensor = ip.preprocess_for_model(
                    self.original_pil, sonar_np, self.device
                )
                start = time.perf_counter()
                with torch.no_grad():
                    output = self.model(rgb_tensor, sonar_tensor)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                enhanced_pil = ip.tensor_to_pil(output, original_size=self.original_pil.size)

            self.finished.emit(enhanced_pil, sonar_np, elapsed_ms)
        except Exception as e:
            self.error.emit(str(e))
