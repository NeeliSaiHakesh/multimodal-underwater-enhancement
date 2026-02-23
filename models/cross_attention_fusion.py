"""
Cross-attention fusion: Query from RGB, Key and Value from Sonar.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CrossAttentionFusion(nn.Module):
    """
    Fuse RGB (query) and Sonar (key, value) via multi-head attention.
    LayerNorm -> MHA -> residual -> FFN -> residual.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm_out = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        rgb_feat: torch.Tensor,
        sonar_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            rgb_feat: (B, C, H, W) RGB feature map.
            sonar_feat: (B, C, H, W) Sonar feature map (same H, W).

        Returns:
            (B, C, H, W) fused feature map.
        """
        B, C, H, W = rgb_feat.shape
        assert sonar_feat.shape == (B, C, H, W), (
            f"Sonar shape {sonar_feat.shape} vs RGB {rgb_feat.shape}"
        )
        assert C == self.embed_dim

        q = rgb_feat.flatten(2).transpose(1, 2)
        kv = sonar_feat.flatten(2).transpose(1, 2)
        assert q.shape == (B, H * W, C) and kv.shape == (B, H * W, C)

        q = self.norm_q(q)
        kv = self.norm_kv(kv)
        attn_out, _ = self.attn(query=q, key=kv, value=kv, need_weights=False)
        x = q + self.dropout(attn_out)
        x = x + self.mlp(self.norm_out(x))
        x = x.transpose(1, 2).reshape(B, C, H, W)
        assert x.shape == (B, C, H, W)
        return x
