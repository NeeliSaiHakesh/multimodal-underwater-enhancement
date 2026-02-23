"""
Loss functions: L1, SSIM, and Perceptual (VGG16) with configurable weights.
"""

import logging
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

logger = logging.getLogger(__name__)


def _gaussian_kernel_2d(size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_1d = g.unsqueeze(0)
    kernel_2d = kernel_1d.t() @ kernel_1d
    return kernel_2d.unsqueeze(0).unsqueeze(0)


def ssim_single_channel(
    pred: torch.Tensor,
    target: torch.Tensor,
    window: torch.Tensor,
    channel: int = 0,
) -> torch.Tensor:
    """SSIM for one channel; pred and target (B, C, H, W), window (1, 1, w, w)."""
    p = pred[:, channel : channel + 1, :, :]
    t = target[:, channel : channel + 1, :, :]
    mu_p = F.conv2d(p, window, padding=window.shape[2] // 2)
    mu_t = F.conv2d(t, window, padding=window.shape[2] // 2)
    mu_p_sq = mu_p ** 2
    mu_t_sq = mu_t ** 2
    mu_pt = mu_p * mu_t
    sigma_p_sq = F.conv2d(p * p, window, padding=window.shape[2] // 2) - mu_p_sq
    sigma_t_sq = F.conv2d(t * t, window, padding=window.shape[2] // 2) - mu_t_sq
    sigma_pt = F.conv2d(p * t, window, padding=window.shape[2] // 2) - mu_pt
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = (2 * mu_pt + C1) * (2 * sigma_pt + C2) / (
        (mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


class SSIMLoss(nn.Module):
    """SSIM loss = 1 - mean(SSIM). Inputs in [0, 1], (B, 3, H, W)."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self._window: torch.Tensor | None = None

    def _get_window(self, x: torch.Tensor) -> torch.Tensor:
        if self._window is None or self._window.device != x.device:
            w = _gaussian_kernel_2d(self.window_size, self.sigma, x.device)
            self._window = w.repeat(3, 1, 1, 1)
        return self._window

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, 0.0, 1.0)
        target = torch.clamp(target, 0.0, 1.0)
        window = self._get_window(pred)
        ssim_r = ssim_single_channel(pred, target, window[:, :1], 0)
        ssim_g = ssim_single_channel(pred, target, window[:, :1], 1)
        ssim_b = ssim_single_channel(pred, target, window[:, :1], 2)
        ssim = (ssim_r + ssim_g + ssim_b) / 3.0
        return (1.0 - ssim).mean()


class VGG16PerceptualLoss(nn.Module):
    """Perceptual loss using VGG16 features at specified layers."""

    LAYER_INDICES = {
        "conv1_1": 0, "relu1_1": 1, "relu1_2": 2,
        "conv2_1": 3, "relu2_1": 4, "relu2_2": 5,
        "conv3_1": 6, "relu3_1": 7, "relu3_2": 8, "relu3_3": 9,
        "conv4_1": 10, "relu4_1": 11, "relu4_2": 12, "relu4_3": 13,
        "conv5_1": 14, "relu5_1": 15, "relu5_2": 16, "relu5_3": 17,
    }

    def __init__(self, layer_names: List[str]) -> None:
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.layer_indices = [self.LAYER_INDICES[n] for n in layer_names]
        self.vgg = vgg
        for p in self.parameters():
            p.requires_grad = False

    def _forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layer_indices:
                feats.append(x)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, 0.0, 1.0)
        target = torch.clamp(target, 0.0, 1.0)
        mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)
        pred_n = (pred - mean) / std
        target_n = (target - mean) / std
        pred_feats = self._forward_features(pred_n)
        target_feats = self._forward_features(target_n)
        loss = sum(F.l1_loss(p, t) for p, t in zip(pred_feats, target_feats))
        return loss


class CombinedLoss(nn.Module):
    """Weighted sum of L1, SSIM, and Perceptual losses."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        perceptual_weight: float = 0.1,
        perceptual_layers: List[str] | None = None,
    ) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        if perceptual_layers is None:
            perceptual_layers = ["relu1_2", "relu2_2", "relu3_3"]
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()
        self.perceptual = VGG16PerceptualLoss(perceptual_layers)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        l1 = self.l1(pred, target)
        ssim = self.ssim(pred, target)
        perc = self.perceptual(pred, target)
        return (
            self.l1_weight * l1
            + self.ssim_weight * ssim
            + self.perceptual_weight * perc
        )
