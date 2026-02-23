"""
Paired RGB and Sonar underwater image dataset.
Validates matching filenames and supports train/test mode.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as F

logger = logging.getLogger(__name__)


class UnderwaterMultimodalDataset(Dataset):
    """
    Dataset for paired RGB (input), sonar (input), and ground-truth enhanced RGB.
    Expects matching filenames across rgb_dir, sonar_dir, and gt_dir.
    """

    def __init__(
        self,
        rgb_dir: str,
        sonar_dir: str,
        gt_dir: str,
        image_size: int = 224,
        mode: str = "train",
        train_ratio: float = 0.8,
        rgb_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> None:
        """
        Args:
            rgb_dir: Directory containing input RGB underwater images.
            sonar_dir: Directory containing sonar images (grayscale).
            gt_dir: Directory containing ground-truth enhanced RGB images.
            image_size: Target spatial size (height and width).
            mode: 'train' or 'test'.
            train_ratio: Fraction of data used for training (rest for test).
            rgb_extensions: Allowed image extensions for pairing.
        """
        self.rgb_dir = Path(rgb_dir)
        self.sonar_dir = Path(sonar_dir)
        self.gt_dir = Path(gt_dir)
        self.image_size = image_size
        self.mode = mode

        for d, name in [
            (self.rgb_dir, "rgb_dir"),
            (self.sonar_dir, "sonar_dir"),
            (self.gt_dir, "gt_dir"),
        ]:
            if not d.exists():
                raise FileNotFoundError(
                    f"Dataset directory not found: {name}={d}. "
                    "Please create directories and add paired images."
                )

        self.pairs = self._collect_pairs(rgb_extensions)
        n = len(self.pairs)
        if n == 0:
            raise ValueError(
                f"No paired images found in rgb_dir={rgb_dir}, sonar_dir={sonar_dir}, "
                f"gt_dir={gt_dir}. Ensure matching filenames across directories."
            )

        split_idx = int(n * train_ratio)
        if mode == "train":
            self.pairs = self.pairs[:split_idx]
        else:
            self.pairs = self.pairs[split_idx:]

        logger.info(
            "Dataset %s: %d samples from %d total pairs.",
            mode,
            len(self.pairs),
            n,
        )

        self.to_tensor = T.ToTensor()
        self.resize = T.Resize((image_size, image_size), antialias=True)
        self.normalize_rgb = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def _collect_pairs(
        self,
        rgb_extensions: Tuple[str, ...],
    ) -> list:
        """Collect (rgb_path, sonar_path, gt_path) with matching stem names."""
        rgb_stems: dict = {}
        for ext in rgb_extensions:
            for p in self.rgb_dir.glob(f"*{ext}"):
                rgb_stems[p.stem] = p

        pairs = []
        for stem, rgb_path in rgb_stems.items():
            sonar_path = self.sonar_dir / f"{stem}.png"
            if not sonar_path.exists():
                sonar_path = self.sonar_dir / f"{stem}.jpg"
            if not sonar_path.exists():
                for ext in (".jpeg", ".bmp"):
                    sonar_path = self.sonar_dir / f"{stem}{ext}"
                    if sonar_path.exists():
                        break
            gt_path = self.gt_dir / f"{stem}.png"
            if not gt_path.exists():
                gt_path = self.gt_dir / f"{stem}.jpg"
            if not gt_path.exists():
                for ext in (".jpeg", ".bmp"):
                    gt_path = self.gt_dir / f"{stem}{ext}"
                    if gt_path.exists():
                        break
            if not sonar_path.exists():
                logger.warning("No sonar match for rgb stem '%s', skipping.", stem)
                continue
            if not gt_path.exists():
                logger.warning("No gt match for rgb stem '%s', skipping.", stem)
                continue
            pairs.append((str(rgb_path), str(sonar_path), str(gt_path)))
        return sorted(pairs)

    def _load_rgb(self, path: str) -> torch.Tensor:
        """Load RGB image, resize, normalize for ViT."""
        img = Image.open(path).convert("RGB")
        x = self.to_tensor(img)
        x = self.resize(x)
        x = self.normalize_rgb(x)
        assert x.shape == (3, self.image_size, self.image_size), (
            f"RGB shape mismatch: {x.shape}"
        )
        return x

    def _load_sonar(self, path: str) -> torch.Tensor:
        """Load sonar as 1-channel tensor in [0, 1], resize."""
        img = Image.open(path).convert("L")
        x = self.to_tensor(img)
        x = self.resize(x)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        assert x.shape == (1, self.image_size, self.image_size), (
            f"Sonar shape mismatch: {x.shape}"
        )
        return x

    def _load_gt(self, path: str) -> torch.Tensor:
        """Load ground-truth RGB, resize, no normalization (values in [0,1])."""
        img = Image.open(path).convert("RGB")
        x = self.to_tensor(img)
        x = self.resize(x)
        x = torch.clamp(x, 0.0, 1.0)
        assert x.shape == (3, self.image_size, self.image_size), (
            f"GT shape mismatch: {x.shape}"
        )
        return x

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb_path, sonar_path, gt_path = self.pairs[index]
        rgb = self._load_rgb(rgb_path)
        sonar = self._load_sonar(sonar_path)
        gt = self._load_gt(gt_path)
        return rgb, sonar, gt
