"""
Sonar image encoder (CNN) producing spatial feature map matching ViT resolution.
"""

import logging
from typing import List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class ConvBlock(nn.Module):
    """Conv2d + BatchNorm2d + ReLU, optional stride for downsample."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SonarEncoder(nn.Module):
    """
    CNN encoder for 1-channel sonar images.
    Output spatial size matches ViT: 224 // patch_size (e.g. 14 for patch16).
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: List[int] = (32, 64, 128, 256, 512),
        embed_dim: int = 768,
        target_size: int = 14,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.target_size = target_size

        layers: List[nn.Module] = []
        prev = in_channels
        for i, ch in enumerate(channels):
            stride = 2 if i > 0 else 1
            layers.append(ConvBlock(prev, ch, stride=stride))
            prev = ch
        self.stages = nn.Sequential(*layers)
        self.final_ch = prev

        self.proj = nn.Conv2d(prev, embed_dim, kernel_size=1)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, 224, 224) sonar grayscale.

        Returns:
            (B, embed_dim, target_size, target_size).
        """
        B, C, H, W = x.shape
        assert C == 1, f"Expected 1 channel, got {C}"
        assert H == 224 and W == 224, f"Expected 224x224, got {H}x{W}"

        x = self.stages(x)
        x = self.proj(x)

        if x.shape[2] != self.target_size or x.shape[3] != self.target_size:
            x = nn.functional.adaptive_avg_pool2d(x, (self.target_size, self.target_size))

        assert x.shape == (B, self.embed_dim, self.target_size, self.target_size)
        return x
