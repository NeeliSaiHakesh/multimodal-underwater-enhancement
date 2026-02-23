"""
Full multimodal underwater enhancement model.
Assembles ViT encoder, sonar encoder, fusion, and decoder.
Supports ablation: rgb_only, concat_fusion, cross_attention_fusion.
"""

import logging
from typing import Literal

import torch
import torch.nn as nn

from models.vit_encoder import ViTRGBEncoder
from models.sonar_encoder import SonarEncoder
from models.cross_attention_fusion import CrossAttentionFusion
from models.decoder import Decoder

logger = logging.getLogger(__name__)

FusionMode = Literal["rgb_only", "concat", "cross_attention"]


class MultimodalEnhancementModel(nn.Module):
    """
    Multimodal underwater image enhancement.
    Input: RGB (B,3,224,224), Sonar (B,1,224,224).
    Output: Enhanced RGB (B,3,224,224) in [0,1].
    """

    def __init__(
        self,
        vit_model: str = "vit_base_patch16_224",
        vit_embed_dim: int = 768,
        patch_size: int = 16,
        sonar_channels: tuple = (32, 64, 128, 256, 512),
        fusion_heads: int = 8,
        fusion_mlp_ratio: float = 4.0,
        fusion_dropout: float = 0.1,
        decoder_channels: tuple = (512, 256, 128, 64),
        fusion_mode: FusionMode = "cross_attention",
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        self.spatial_size = 224 // patch_size

        self.rgb_encoder = ViTRGBEncoder(
            model_name=vit_model,
            embed_dim=vit_embed_dim,
            patch_size=patch_size,
        )
        self.sonar_encoder = SonarEncoder(
            in_channels=1,
            channels=list(sonar_channels),
            embed_dim=vit_embed_dim,
            target_size=self.spatial_size,
        )

        if fusion_mode == "cross_attention":
            self.fusion = CrossAttentionFusion(
                embed_dim=vit_embed_dim,
                num_heads=fusion_heads,
                mlp_ratio=fusion_mlp_ratio,
                dropout=fusion_dropout,
            )
            self.concat_proj = None
            decoder_in = vit_embed_dim
        elif fusion_mode == "concat":
            self.fusion = None
            self.concat_proj = nn.Conv2d(vit_embed_dim * 2, vit_embed_dim, 1)
            decoder_in = vit_embed_dim
        else:
            self.fusion = None
            self.concat_proj = None
            decoder_in = vit_embed_dim

        self.decoder = Decoder(
            in_channels=decoder_in,
            channels=list(decoder_channels),
            out_size=224,
        )

    def forward(
        self,
        rgb: torch.Tensor,
        sonar: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            rgb: (B, 3, 224, 224) normalized RGB input.
            sonar: (B, 1, 224, 224) sonar input.

        Returns:
            (B, 3, 224, 224) enhanced RGB in [0, 1].
        """
        rgb_feat = self.rgb_encoder(rgb)
        assert rgb_feat.shape[2] == self.spatial_size and rgb_feat.shape[3] == self.spatial_size

        if self.fusion_mode == "rgb_only":
            fused = rgb_feat
        else:
            sonar_feat = self.sonar_encoder(sonar)
            assert sonar_feat.shape == rgb_feat.shape, (
                f"Sonar {sonar_feat.shape} vs RGB {rgb_feat.shape}"
            )
            if self.fusion_mode == "cross_attention":
                fused = self.fusion(rgb_feat, sonar_feat)
            else:
                fused = self.concat_proj(torch.cat([rgb_feat, sonar_feat], dim=1))

        out = self.decoder(fused)
        return out
