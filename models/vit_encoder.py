"""
RGB encoder using pretrained Vision Transformer (timm).
Extracts patch tokens and reshapes to spatial feature map.
"""

import logging
import torch
import torch.nn as nn
import timm

logger = logging.getLogger(__name__)


class ViTRGBEncoder(nn.Module):
    """
    Encodes RGB image using a pretrained ViT backbone.
    Uses forward_features(), discards CLS token, reshapes patch tokens to (B, C, H, W).
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        embed_dim: int = 768,
        patch_size: int = 16,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.spatial_size = 224 // patch_size
        assert self.spatial_size * self.spatial_size == (224 // patch_size) ** 2

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        out_dim = self.backbone.embed_dim
        if out_dim != embed_dim:
            self.proj = nn.Conv2d(out_dim, embed_dim, 1)
        else:
            self.proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) normalized RGB.

        Returns:
            (B, embed_dim, H, W) where H = W = 224 // patch_size.
        """
        B, C, H_in, W_in = x.shape
        assert H_in == 224 and W_in == 224, f"Expected 224x224, got {H_in}x{W_in}"

        features = self.backbone.forward_features(x)
        assert features.dim() == 3, f"Expected (B, N, C), got {features.shape}"
        B, N, C = features.shape
        num_patches = self.spatial_size * self.spatial_size
        assert N == num_patches + 1, (
            f"Expected {num_patches + 1} tokens (patches + CLS), got {N}"
        )

        patch_tokens = features[:, 1:, :]
        assert patch_tokens.shape == (B, num_patches, C)

        h = w = self.spatial_size
        out = patch_tokens.transpose(1, 2).reshape(B, C, h, w)
        assert out.shape == (B, C, h, w)

        out = self.proj(out)
        assert out.shape[1] == self.embed_dim, (
            f"embed_dim mismatch: {out.shape[1]} vs {self.embed_dim}"
        )
        return out
