"""
Image quality metrics: PSNR, SSIM, UIQM, UCIQE.
Proper tensor-to-numpy, clamping, RGB handling.
"""

import logging
from typing import Tuple

import torch
import numpy as np

logger = logging.getLogger(__name__)


def _to_numpy_uint8(x: torch.Tensor) -> np.ndarray:
    """Clamp to [0,1], convert to numpy uint8 [0,255], (H,W,3) or (H,W)."""
    x = x.detach().cpu().float().clamp(0.0, 1.0)
    if x.dim() == 4:
        x = x[0]
    if x.dim() == 3 and x.shape[0] == 3:
        x = x.permute(1, 2, 0)
    return (x.numpy() * 255).astype(np.uint8)


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """PSNR in dB. Inputs (B,3,H,W) or (3,H,W) in [0,1]."""
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-10:
        return 100.0
    return 10.0 * np.log10(1.0 / mse)


def ssim_metric(pred: torch.Tensor, target: torch.Tensor) -> float:
    """SSIM score in [0,1]. Use skimage or simple implementation."""
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    try:
        from skimage.metrics import structural_similarity as ssim_func
    except ImportError:
        return _ssim_simple(pred, target)
    p = _to_numpy_uint8(pred)
    t = _to_numpy_uint8(target)
    if p.ndim == 2:
        return float(ssim_func(p, t, data_range=255))
    return float(ssim_func(p, t, channel_axis=2, data_range=255))


def _ssim_simple(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Fallback SSIM without skimage: mean of per-channel SSIM-like."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_p = pred.mean(dim=(-2, -1), keepdim=True)
    mu_t = target.mean(dim=(-2, -1), keepdim=True)
    sigma_p_sq = (pred ** 2).mean(dim=(-2, -1), keepdim=True) - mu_p ** 2
    sigma_t_sq = (target ** 2).mean(dim=(-2, -1), keepdim=True) - mu_t ** 2
    sigma_pt = (pred * target).mean(dim=(-2, -1), keepdim=True) - mu_p * mu_t
    s = (2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2) / (
        (mu_p ** 2 + mu_t ** 2 + C1) * (sigma_p_sq + sigma_t_sq + C2)
    )
    return float(s.clamp(0.0, 1.0).mean().item())


def _rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """Convert RGB [0,255] to YCbCr, return Y channel for UCIQE."""
    if img.ndim == 2:
        return img.astype(np.float64)
    img = img.astype(np.float64) / 255.0
    y = 65.481 * img[:, :, 0] + 128.553 * img[:, :, 1] + 24.966 * img[:, :, 2] + 16
    return y


def uiqm(img: np.ndarray) -> float:
    """
    Underwater Image Quality Measure (UICM + UISM + UIConM).
    img: (H,W,3) uint8 RGB.
    """
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    img = np.clip(img, 0, 255).astype(np.float64) / 255.0
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    uicm = -0.0268 * np.sqrt(np.mean(rg ** 2)) + 0.1586 * np.sqrt(np.mean(yb ** 2))
    uicm = np.clip(uicm, 0, 1)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = sobel_x.T
    gx = _convolve2d(gray, sobel_x)
    gy = _convolve2d(gray, sobel_y)
    gmag = np.sqrt(gx ** 2 + gy ** 2)
    uism = np.mean(gmag)
    uism = np.clip(uism, 0, 1)
    uiconm = np.std(gray)
    uiconm = np.clip(uiconm / 0.5, 0, 1)
    return 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm


def _convolve2d(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    from scipy.ndimage import convolve
    return convolve(a, k, mode="reflect")


def uciqe(img: np.ndarray) -> float:
    """
    Underwater Color Image Quality Evaluation.
    img: (H,W,3) uint8 RGB.
    """
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    y = _rgb_to_ycbcr(img)
    y_flat = y.flatten()
    sigma_c = np.std(y_flat)
    chroma = np.sqrt(
        (img[:, :, 0].astype(np.float64) - img[:, :, 1].astype(np.float64)) ** 2
        + (img[:, :, 0].astype(np.float64) - img[:, :, 2].astype(np.float64)) ** 2
        + (img[:, :, 1].astype(np.float64) - img[:, :, 2].astype(np.float64)) ** 2
    )
    con_l = np.mean(chroma)
    return 0.2680 * sigma_c + 0.5812 * con_l


def compute_all_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict:
    """
    Compute PSNR, SSIM, UIQM, UCIQE for batch or single image.
    pred, target: (B,3,H,W) or (3,H,W) in [0,1].
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    psnr_val = psnr(pred, target)
    ssim_val = ssim_metric(pred, target)
    p = _to_numpy_uint8(pred)
    t = _to_numpy_uint8(target)
    if p.ndim == 3:
        uiqm_pred = uiqm(p)
        uciqe_pred = uciqe(p)
        uiqm_gt = uiqm(t)
        uciqe_gt = uciqe(t)
    else:
        uiqm_pred = uiqm_gt = uciqe_pred = uciqe_gt = 0.0
    return {
        "psnr": psnr_val,
        "ssim": ssim_val,
        "uiqm": uiqm_pred,
        "uciqe": uciqe_pred,
        "uiqm_gt": uiqm_gt,
        "uciqe_gt": uciqe_gt,
    }


def compute_batch_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict:
    """Average metrics over batch (B,3,H,W)."""
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    B = pred.shape[0]
    psnr_list = [psnr(pred[i : i + 1], target[i : i + 1]) for i in range(B)]
    ssim_list = [ssim_metric(pred[i : i + 1], target[i : i + 1]) for i in range(B)]
    uiqm_list = []
    uciqe_list = []
    for i in range(B):
        p = _to_numpy_uint8(pred[i : i + 1])
        uiqm_list.append(uiqm(p))
        uciqe_list.append(uciqe(p))
    return {
        "psnr": float(np.mean(psnr_list)),
        "ssim": float(np.mean(ssim_list)),
        "uiqm": float(np.mean(uiqm_list)),
        "uciqe": float(np.mean(uciqe_list)),
    }
