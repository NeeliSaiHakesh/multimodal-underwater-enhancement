"""Loss functions for underwater image enhancement."""

from losses.losses import (
    SSIMLoss,
    VGG16PerceptualLoss,
    CombinedLoss,
)

__all__ = ["SSIMLoss", "VGG16PerceptualLoss", "CombinedLoss"]
