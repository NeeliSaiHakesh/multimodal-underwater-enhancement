"""
Image loading, sonar simulation, and preprocessing helpers.
"""

from __future__ import annotations

import io
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T


ImageSize = Tuple[int, int]


def load_image(path: str) -> Tuple[Image.Image, np.ndarray]:
    """
    Load an RGB image from disk.

    Returns:
        (PIL.Image RGB, numpy RGB float32 in [0, 1]).
    """
    img = Image.open(path).convert("RGB")
    np_img = np.asarray(img).astype(np.float32) / 255.0
    return img, np_img


def pil_to_tk_bytes(img: Image.Image, max_size: ImageSize) -> bytes:
    """
    Resize image to fit within max_size and return PNG bytes.
    Kept for API compatibility; PyQt6 uses QPixmap from PIL/numpy directly.
    """
    img = img.copy()
    img.thumbnail(max_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_fake_sonar(image_np: np.ndarray) -> np.ndarray:
    """
    Generate a fake sonar-like structural map from an RGB image.
    """
    if image_np.dtype != np.float32:
        image_np = image_np.astype(np.float32)
    if image_np.max() > 1.0:
        image_np = image_np / 255.0

    rgb_uint8 = (np.clip(image_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    blurred = cv2.GaussianBlur(edges, (5, 5), 1.0)
    sonar = blurred.astype(np.float32) / 255.0
    return sonar


def preprocess_for_model(
    rgb_pil: Image.Image,
    sonar_np: np.ndarray,
    device: torch.device,
    image_size: int = 224,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Preprocess RGB and sonar arrays for model input.
    """
    transform_rgb = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    rgb_tensor = transform_rgb(rgb_pil).unsqueeze(0).to(device)
    sonar_resized = cv2.resize(
        sonar_np,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    sonar_tensor = torch.from_numpy(sonar_resized).unsqueeze(0).unsqueeze(0)
    sonar_tensor = sonar_tensor.to(device)
    return rgb_tensor, sonar_tensor


def classical_enhancement(rgb_np: np.ndarray) -> np.ndarray:
    """
    Apply a classical enhancement pipeline (CLAHE + saturation) to an RGB image.
    """
    rgb_np = np.clip(rgb_np.astype(np.float32), 0.0, 1.0)
    rgb_uint8 = (rgb_np * 255.0).astype(np.uint8)
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    lab = cv2.merge([l_ch, a_ch, b_ch])
    rgb_uint8 = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    s_ch = np.clip(s_ch.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)
    hsv = cv2.merge([h_ch, s_ch, v_ch])
    rgb_uint8 = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    out = rgb_uint8.astype(np.float32) / 255.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def enhanced_np_to_pil(rgb_np: np.ndarray, original_size: ImageSize) -> Image.Image:
    """
    Convert enhanced RGB numpy array (float32 [0, 1]) to a PIL image.
    """
    np_img = (np.clip(rgb_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(np_img)
    pil_img = pil_img.resize(original_size, Image.LANCZOS)
    return pil_img


def tensor_to_pil(
    tensor: torch.Tensor,
    original_size: ImageSize,
) -> Image.Image:
    """
    Convert model output tensor in [0, 1] to a resized RGB PIL image.
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    tensor = tensor.detach().cpu().float().clamp(0.0, 1.0)
    np_img = tensor.permute(1, 2, 0).numpy()
    np_img = (np_img * 255.0).clip(0, 255).astype(np.uint8)
    pil_img = Image.fromarray(np_img)
    pil_img = pil_img.resize(original_size, Image.LANCZOS)
    return pil_img
