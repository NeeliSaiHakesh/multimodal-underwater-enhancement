"""
Decoder: fused feature map -> enhanced RGB [0, 1].
Upsamples via bilinear and conv blocks to 224x224, final 3-channel sigmoid.
"""

import logging
from typing import List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class DecoderBlock(nn.Module):
    """Upsample (bilinear) + Conv + BN + ReLU."""

    def __init__(self, in_ch: int, out_ch: int, scale: int = 2) -> None:
        super().__init__()
        self.scale = scale
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale > 1:
            x = nn.functional.interpolate(
                x,
                scale_factor=self.scale,
                mode="bilinear",
                align_corners=False,
            )
        return self.act(self.bn(self.conv(x)))


class Decoder(nn.Module):
    """
    Decodes fused (B, C, H, W) to enhanced RGB (B, 3, 224, 224) in [0, 1].
    """

    def __init__(
        self,
        in_channels: int,
        channels: List[int] = (512, 256, 128, 64),
        out_size: int = 224,
    ) -> None:
        super().__init__()
        self.out_size = out_size
        layers: List[nn.Module] = []
        prev = in_channels
        for i, ch in enumerate(channels):
            scale = 2
            layers.append(DecoderBlock(prev, ch, scale=scale))
            prev = ch
        self.blocks = nn.Sequential(*layers)
        self.final = nn.Conv2d(prev, 3, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) fused features (e.g. H=W=14).

        Returns:
            (B, 3, out_size, out_size) in [0, 1].
        """
        x = self.blocks(x)
        x = nn.functional.interpolate(
            x,
            size=(self.out_size, self.out_size),
            mode="bilinear",
            align_corners=False,
        )
        x = self.sigmoid(self.final(x))
        x = torch.clamp(x, 0.0, 1.0)
        assert x.shape[1] == 3 and x.shape[2] == self.out_size and x.shape[3] == self.out_size
        return x
