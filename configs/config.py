"""
Configuration for Multimodal Underwater Image Enhancement.
All hyperparameters and paths are centralized here.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class DataConfig:
    """Dataset and data loading configuration."""

    rgb_dir: str = "data/rgb"
    sonar_dir: str = "data/sonar"
    gt_dir: str = "data/gt"
    image_size: int = 224
    train_ratio: float = 0.8
    batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    vit_model: str = "vit_base_patch16_224"
    vit_embed_dim: int = 768
    patch_size: int = 16
    sonar_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256, 512])
    fusion_heads: int = 8
    fusion_dim: int = 768
    fusion_mlp_ratio: float = 4.0
    fusion_dropout: float = 0.1
    decoder_channels: List[int] = field(default_factory=lambda: [512, 256, 128, 64])


@dataclass
class LossConfig:
    """Loss function weights (configurable)."""

    l1_weight: float = 1.0
    ssim_weight: float = 0.5
    perceptual_weight: float = 0.1
    perceptual_layers: List[str] = field(
        default_factory=lambda: ["relu1_2", "relu2_2", "relu3_3"]
    )


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_amp: bool = True
    save_dir: str = "checkpoints"
    log_interval: int = 10
    val_interval: int = 1
    seed: int = 42


@dataclass
class Config:
    """Master configuration aggregating all sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: Optional[str] = None

    def __post_init__(self) -> None:
        """Resolve paths and device after initialization."""
        self.data.rgb_dir = str(Path(self.data.rgb_dir).resolve())
        self.data.sonar_dir = str(Path(self.data.sonar_dir).resolve())
        self.data.gt_dir = str(Path(self.data.gt_dir).resolve())
        self.train.save_dir = str(Path(self.train.save_dir).resolve())


def get_default_config() -> Config:
    """Return default configuration."""
    return Config()
