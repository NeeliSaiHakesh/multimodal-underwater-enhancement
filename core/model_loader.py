"""
Model loading and device detection utilities for the desktop application.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import torch

from models.multimodal_model import MultimodalEnhancementModel

logger = logging.getLogger(__name__)


def detect_device() -> torch.device:
    """
    Detect the best available device in strict order:
    CUDA -> MPS -> CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_model() -> MultimodalEnhancementModel:
    """
    Construct the multimodal enhancement model in cross-attention mode.
    """
    model = MultimodalEnhancementModel(fusion_mode="cross_attention")
    return model


def load_model(device: torch.device) -> Tuple[MultimodalEnhancementModel, str]:
    """
    Load the model and checkpoint, move to device, and set eval mode.

    Args:
        device: Target torch.device.

    Returns:
        (model, status_string) where status_string describes load status.
    """
    model = _build_model()
    ckpt_path = Path("checkpoints") / "best_model.pth"
    status = "Demo Mode (no checkpoint)"

    if ckpt_path.exists():
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state_dict, strict=False)
            status = "Loaded"
        except Exception as exc:
            logger.exception("Failed to load checkpoint '%s': %s", ckpt_path, exc)
            status = "Demo Mode (checkpoint load failed)"
    else:
        print("Checkpoint not found. Running in demo mode (random weights).")

    model.to(device)
    model.eval()
    return model, status
